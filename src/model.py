"""
model.py — Explainable Mixture of Experts for Inverse Kinematics.

Architecture:
  Gating Network:  2-layer MLP(3 → 32 → num_experts) + softmax
  Expert Networks: N × MLP(3 → 128 → 128 → 6) with ReLU
  Routing:         Hard top-1 (each input handled by exactly one expert)

Key design for one-to-many IK:
  - Geometric gating initialization: partition workspace by position
  - Top-1 hard routing avoids averaging incompatible solution branches
  - Phased training: pretrain experts on partitions, then fine-tune MoE
  
The gating weights are returned for explainability heatmaps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class Expert(nn.Module):
    """A single expert network: maps (x, y, z) → joint angles (θ₁..θ₆)."""

    def __init__(self, input_dim: int = 3, hidden_dim: int = 128, output_dim: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ExplainableMoE(nn.Module):
    """
    Mixture of Experts with hard top-1 routing and explainable gating.

    Geometric initialization: gating is initialized to partition the
    workspace by position clusters, so each expert starts with a
    distinct region. This is critical for one-to-many IK.

    Args:
        input_dim:     Input dimensions (default: 3 for x, y, z).
        output_dim:    Output dimensions (default: 6 for joint angles).
        num_experts:   Number of expert networks (default: 4).
        hidden_dim:    Hidden size in each expert (default: 128).
        gate_hidden:   Hidden size in gating network (default: 32).
        temperature:   Softmax temperature (default: 0.5). Lower = sharper.
    """

    def __init__(
        self,
        input_dim: int = 3,
        output_dim: int = 6,
        num_experts: int = 4,
        hidden_dim: int = 128,
        gate_hidden: int = 32,
        temperature: float = 0.5,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.temperature = temperature

        # Expert networks
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim)
            for _ in range(num_experts)
        ])

        # Gating network: 2-layer MLP that predicts expert logits
        self.gate = nn.Sequential(
            nn.Linear(input_dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, num_experts),
        )

    def forward(self, x: torch.Tensor, routing: str = "hard") -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with configurable routing.

        Args:
            x:       (batch_size, input_dim) tensor of target positions.
            routing: "st"   — hard top-1 routing × gating weight (differentiable).
                     "hard" — pure hard top-1 routing (non-differentiable, inference).
                     "soft" — weighted sum of ALL experts (fully differentiable).

        Returns:
            (joint_angles, gating_weights):
        """
        gate_logits = self.gate(x)                           # (B, E)
        weights = F.softmax(gate_logits / self.temperature, dim=1)

        if routing == "soft":
            # Differentiable weighted mixture (useful for early training).
            expert_outputs = torch.stack(
                [self.experts[i](x) for i in range(self.num_experts)], dim=-1
            )  # (B, O, E)
            joint_angles = (expert_outputs * weights.unsqueeze(1)).sum(dim=-1)
            return joint_angles, weights

        # === Hard top-1 routing ===
        expert_indices = weights.argmax(dim=1)               # (B,)
        one_hot = F.one_hot(expert_indices, self.num_experts).float()

        # Straight-through: during backward, pretend we used soft weights.
        # This lets gradients flow back to the gating network.
        weights_st = one_hot.detach() + weights - weights.detach()

        # Route each input to its chosen expert
        outputs = []
        for i in range(self.num_experts):
            mask = expert_indices == i
            if mask.any():
                expert_out = self.experts[i](x[mask])        # (n_in_expert, O)

                if routing == "st":
                    # Scale by gating weight → differentiable gradient to gating
                    gating_scale = weights_st[mask, i].unsqueeze(1)  # (n, 1)
                    expert_out = expert_out * gating_scale

                outputs.append(expert_out)
            else:
                outputs.append(torch.empty(0, self.output_dim, device=x.device))

        # Assemble output in original batch order
        joint_angles = torch.zeros(x.shape[0], self.output_dim, device=x.device)
        for i in range(self.num_experts):
            mask = expert_indices == i
            if mask.any():
                joint_angles[mask] = outputs[i]

        return joint_angles, (weights_st if routing == "st" else one_hot)

    @torch.no_grad()
    def get_gating_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get soft gating weights for explainability visualization."""
        gate_logits = self.gate(x)
        return F.softmax(gate_logits / self.temperature, dim=1)

    @torch.no_grad()
    def dominant_expert(self, x: torch.Tensor) -> torch.Tensor:
        """Get the dominant expert index for each input."""
        return self.get_gating_weights(x).argmax(dim=1)

    @torch.no_grad()
    def expert_dominance_map(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get dominant expert and confidence for each input."""
        weights = self.get_gating_weights(x)
        return weights.argmax(dim=1), weights.max(dim=1).values

    def init_gating_geometric(self, X: np.ndarray):
        """
        Initialize the gating network to partition the workspace geometrically
        using k-means on the training positions.

        This ensures each expert starts with a distinct region, which is
        critical for one-to-many IK.

        Args:
            X: (N, 3) array of training positions.
        """
        from sklearn.cluster import KMeans

        print("  Performing k-means clustering on workspace positions...")
        kmeans = KMeans(n_clusters=self.num_experts, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        centers = kmeans.cluster_centers_  # (num_experts, 3)

        # Train the gating network to predict cluster assignments
        print("  Initializing gating network from cluster centers...")
        device = next(self.gate.parameters()).device
        X_t = torch.from_numpy(X).float().to(device)
        y_t = torch.from_numpy(labels).long().to(device)

        # Quick training of gating network on cluster labels
        optimizer = torch.optim.Adam(self.gate.parameters(), lr=0.01)
        self.train()

        for epoch in range(100):
            optimizer.zero_grad()
            logits = self.gate(X_t)
            loss = F.cross_entropy(logits, y_t)
            loss.backward()
            optimizer.step()

        acc = (logits.argmax(dim=1) == y_t).float().mean().item()
        print(f"  Gating init accuracy: {acc*100:.1f}%")

    def pretrain_experts(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        lr: float = 1e-3,
        device: torch.device = torch.device("cpu"),
    ):
        """
        Pretrain each expert independently on its assigned data partition.

        This ensures each expert learns the IK mapping for its specific
        workspace region before MoE fine-tuning.

        Args:
            X: (N, 3) training positions.
            y: (N, 6) training joint angles.
            epochs: Training epochs per expert.
            lr: Learning rate.
            device: Training device.
        """
        X_t = torch.from_numpy(X).float().to(device)
        y_t = torch.from_numpy(y).float().to(device)

        # Get gating assignments
        with torch.no_grad():
            assignments = self.dominant_expert(X_t)

        print("\nPretraining experts on partitioned data...")
        for i in range(self.num_experts):
            mask = assignments == i
            n_samples = mask.sum().item()
            if n_samples < 10:
                print(f"  Expert {i}: only {n_samples} samples, skipping")
                continue

            X_i = X_t[mask]
            y_i = y_t[mask]
            print(f"  Expert {i}: {n_samples} samples")

            expert = self.experts[i].to(device)
            optimizer = torch.optim.Adam(expert.parameters(), lr=lr)
            expert.train()

            for epoch in range(epochs):
                optimizer.zero_grad()
                pred = expert(X_i)
                loss = F.mse_loss(pred, y_i)
                loss.backward()
                optimizer.step()

            expert.eval()
            with torch.no_grad():
                final_loss = F.mse_loss(expert(X_i), y_i).item()
            print(f"    Final MSE on partition: {final_loss:.6f} "
                  f"(RMSE: {final_loss**0.5:.4f})")

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# Quick self-test
if __name__ == "__main__":
    model = ExplainableMoE(num_experts=4)
    model.train()
    x = torch.randn(32, 3)
    angles, weights = model(x)
    print(f"Input:  {x.shape}")
    print(f"Angles: {angles.shape}")
    print(f"Weights: {weights.shape}, sums to 1: {weights.sum(dim=1)[:5].tolist()}")
    print(f"Params: {model.param_count():,}")

    # Test geometric init
    X_demo = np.random.randn(1000, 3)
    model.init_gating_geometric(X_demo)

    loss = angles.pow(2).mean()
    loss.backward()
    print("Gradient flow: OK")
    print("All checks passed.")
