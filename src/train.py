"""
train.py — MoE training with straight-through hard routing.

Architecture:  ExplainableMoE with hard top-1 routing.
Training:      Straight-through estimator — forward uses hard routing,
               backward propagates gradients through the gating weights.

This gives the gating network direct feedback on routing quality:
  When I route this sample to the wrong expert, my gating weight
  is punished, so I learn to route better.

Phases:
  1. Geometric gating init (k-means on workspace positions)
  2. Expert pretraining on hard partitions
  3. ST hard-routing fine-tuning (all experts and gating learn jointly)

Usage:
    python3.12 src/train.py --dataset data/ik_dataset.npz \
        --num-experts 4 --epochs 200
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import create_train_val_loaders
from src.model import ExplainableMoE


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train one epoch with ST hard routing + oracle gating supervision.

    Oracle loss: evaluate all experts on every sample, then penalise the
    gating network whenever it routes to a sub-optimal expert.
    This gives the gating DIRECT supervision about which expert to pick.
    """
    model.train()
    total_mse = 0.0
    total_aux = 0.0
    num_batches = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        # ── Main: ST hard-routing forward pass ──
        pred_angles, _ = model(X_batch, routing="st")
        mse_loss = F.mse_loss(pred_angles, y_batch)

        # ── Oracle: which expert is best for each sample? ──
        with torch.no_grad():
            expert_preds = torch.stack(
                [model.experts[i](X_batch) for i in range(model.num_experts)], dim=-1
            )  # (B, 6, E)
            expert_err = (expert_preds - y_batch.unsqueeze(-1)).pow(2).mean(dim=1)
            oracle = F.softmin(expert_err / 0.05, dim=-1)  # (B, E) sharp

        # ── Auxiliary: KL between gating logits and oracle ──
        gate_logits = model.gate(X_batch)  # (B, E)
        log_gating = F.log_softmax(gate_logits / model.temperature, dim=-1)
        aux_loss = F.kl_div(log_gating, oracle, reduction="batchmean")

        loss = mse_loss + 0.05 * aux_loss
        loss.backward()
        optimizer.step()

        total_mse += mse_loss.item()
        total_aux += aux_loss.item()
        num_batches += 1

    return total_mse / num_batches


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    """Validate with pure hard routing (no scale factor)."""
    model.eval()
    model.temperature = 0.5
    all_preds = []
    all_targets = []
    all_dominant = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        pred_angles, weights = model(X_batch, routing="hard")

        all_preds.append(pred_angles.cpu())
        all_targets.append(y_batch.cpu())
        all_dominant.append(weights.argmax(dim=1).cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    all_dominant = torch.cat(all_dominant)

    joint_mse = (all_preds - all_targets).pow(2).mean(dim=0)  # (6,) per-joint MSE
    avg_mse = joint_mse.mean().item()  # average across all 6 joints

    expert_util = torch.bincount(all_dominant, minlength=model.num_experts).float()
    expert_util = expert_util / expert_util.sum()

    return {
        "mse": avg_mse,
        "rmse": np.sqrt(avg_mse),
        "joint_mse": joint_mse.numpy(),
        "expert_utilization": expert_util.numpy(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train Explainable MoE with straight-through hard routing"
    )
    parser.add_argument("--dataset", default="data/ik_dataset.npz")
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--no-pretrain", action="store_true",
                        help="Skip expert pretraining (faster)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cpu" if args.no_cuda else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print("\n=== Phase 0: Load Data ===")
    train_loader, val_loader, dataset = create_train_val_loaders(
        data_path=args.dataset,
        val_split=args.val_split,
        batch_size=args.batch_size,
        normalize=True,
        seed=args.seed,
    )
    print(f"  Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")

    raw_data = np.load(args.dataset)
    X_raw = raw_data["X"].astype(np.float32)
    y_raw = raw_data["y"].astype(np.float32)

    # Build model
    print(f"\n=== Phase 1: Build Model ({args.num_experts} experts) ===")
    model = ExplainableMoE(
        input_dim=3, output_dim=6,
        num_experts=args.num_experts,
        hidden_dim=args.hidden_dim,
    ).to(device)
    print(f"  Total params: {model.param_count():,}")

    # Phase 2: Geometric gating initialization
    print(f"\n=== Phase 2: Geometric Gating Initialization ===")
    model.init_gating_geometric(X_raw)

    # Evaluate before pretraining
    print("\n  Gating evaluation:")
    val_before = validate(model, val_loader, device)
    print(f"    Val MSE: {val_before['mse']:.6f} (RMSE: {val_before['rmse']:.4f})")
    util_str = ", ".join([f"E{i}: {u*100:.1f}%" for i, u in
                          enumerate(val_before["expert_utilization"])])
    print(f"    Expert utilization: {util_str}")

    # Phase 3: Expert pretraining on hard partitions (optional)
    if not args.no_pretrain:
        print(f"\n=== Phase 3: Expert Pretraining (50 epochs each) ===")
        model.pretrain_experts(
            X_raw, y_raw,
            epochs=50,
            lr=args.lr,
            device=device,
        )

        print("\n  After expert pretraining:")
        val_mid = validate(model, val_loader, device)
        print(f"    Val MSE: {val_mid['mse']:.6f} (RMSE: {val_mid['rmse']:.4f})")
        util_str = ", ".join([f"E{i}: {u*100:.1f}%" for i, u in
                              enumerate(val_mid["expert_utilization"])])
        print(f"    Expert utilization: {util_str}")
    else:
        print("\n=== Phase 3: Expert Pretraining (skipped) ===")

    # Phase 4: Straight-through hard-routing fine-tuning
    print(f"\n=== Phase 4: ST Hard-Routing (w/ oracle aux loss, {args.epochs} epochs) ===")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\n{'Epoch':>6} | {'Train MSE':>10} | {'Val MSE':>10} | {'RMSE':>8} | "
          f"{'Util':>10} | {'Time':>6}")
    print("-" * 65)

    best_val_mse = float("inf")
    best_val_rmse = 0.0
    best_state = None
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_mse = train_epoch(model, train_loader, optimizer, device)
        val_metrics = validate(model, val_loader, device)

        epoch_time = time.time() - epoch_start

        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            best_val_rmse = val_metrics["rmse"]
            best_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mse": best_val_mse,
                "config": {
                    "num_experts": args.num_experts,
                    "hidden_dim": args.hidden_dim,
                },
                "normalization": dataset.get_normalization_stats(),
            }

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            util_str = f"sigma={val_metrics['expert_utilization'].std():.3f}"
            print(
                f"{epoch:>6} | {train_mse:>10.6f} | {val_metrics['mse']:>10.6f} | "
                f"{val_metrics['rmse']:>8.5f} | {util_str:>10} | {epoch_time:>5.1f}s"
            )

    total_time = time.time() - start_time

    # Save best model
    if best_state:
        best_path = os.path.join(args.output_dir, "best_model.pt")
        torch.save(best_state, best_path)

    latest_path = os.path.join(args.output_dir, "latest_model.pt")
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "val_mse": val_metrics["mse"],
        "config": {
            "num_experts": args.num_experts,
            "hidden_dim": args.hidden_dim,
        },
        "normalization": dataset.get_normalization_stats(),
    }, latest_path)

    # Final summary
    print("\n" + "=" * 65)
    print(f"Training complete! ({total_time:.1f}s)")
    print(f"Best val MSE:  {best_val_mse:.6f} (RMSE: {best_val_rmse:.4f})")

    if best_state:
        model.load_state_dict(best_state["model_state_dict"])
        best_metrics = validate(model, val_loader, device)
    else:
        best_metrics = val_metrics

    joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    print("\nPer-joint RMSE (best):")
    for i, name in enumerate(joint_names):
        print(f"  {name}: RMSE = {np.sqrt(best_metrics['joint_mse'][i]):.5f} rad")

    print("\nExpert utilization (best):")
    for i, u in enumerate(best_metrics["expert_utilization"]):
        print(f"  Expert {i}: {u*100:.1f}% of inputs")

    print(f"\nModels saved:")
    print(f"  Best:  {best_path}")
    print(f"  Final: {latest_path}")


if __name__ == "__main__":
    main()
