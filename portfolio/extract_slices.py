"""Extract individual z-level heatmap slices from gating_surface.bin as PNGs."""
import struct
import numpy as np
from PIL import Image
import os, json

BIN = os.path.join(os.path.dirname(__file__), 'visualizations', 'gating_surface.bin')
META = os.path.join(os.path.dirname(__file__), 'visualizations', 'gating_meta.json')
OUT = os.path.join(os.path.dirname(__file__), 'visualizations')

os.makedirs(OUT, exist_ok=True)

with open(BIN, 'rb') as f:
    data = f.read()

header = struct.unpack_from('=iiiiii', data, 0)
num_exp, num_z, H, W, vert_count, tri_count = header
print(f'Header: {num_exp} experts, {num_z} z-levels, grid {H}×{W}')

# Z levels
z_levels = []
offset = 24
for i in range(num_z):
    z = struct.unpack_from('=f', data, offset)[0]
    z_levels.append(z)
    offset += 4
print(f'Z levels: {z_levels}')

# Skip expert colors
offset += num_exp * 3 * 4

# Per z-level data
vert_bytes = vert_count * 3 * 4
color_bytes = vert_count * 3 * 4
index_bytes = tri_count * 3 * 4

# Load metadata
with open(META) as f:
    meta = json.load(f)
expert_colors = meta['expert_colors_rgb']  # [[r,g,b], ...] 0-255

for iz in range(num_z):
    # Read vertices and colors for this z-level
    verts = np.frombuffer(data, dtype=np.float32, count=vert_count*3,
                          offset=offset).reshape(vert_count, 3)
    offset += vert_bytes
    colors = np.frombuffer(data, dtype=np.float32, count=vert_count*3,
                           offset=offset).reshape(vert_count, 3)
    offset += color_bytes
    # Skip indices
    offset += index_bytes

    z = z_levels[iz]

    # Reshape to grid (H×W), upscale for display
    SCALE = 4
    out_h, out_w = H * SCALE, W * SCALE

    img_large = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    conf_large = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    for j in range(H):
        for i in range(W):
            idx = j * W + i
            c = colors[idx]
            rgb = [int(c[0]*255), int(c[1]*255), int(c[2]*255)]

            # Find closest expert for confidence
            best_dist = float('inf')
            for e, ec in enumerate(expert_colors):
                ec_norm = [ec[0]/255, ec[1]/255, ec[2]/255]
                d = (c[0]-ec_norm[0])**2 + (c[1]-ec_norm[1])**2 + (c[2]-ec_norm[2])**2
                if d < best_dist:
                    best_dist = d
            conf = 1.0 - min(best_dist * 2.0, 1.0)
            gray = int(conf * 255)
            conf_rgb = [gray, int(gray*0.3), int(gray*0.6)]

            # Fill SCALE×SCALE block
            for dj in range(SCALE):
                for di in range(SCALE):
                    img_large[(H-1-j)*SCALE + dj, i*SCALE + di] = rgb
                    conf_large[(H-1-j)*SCALE + dj, i*SCALE + di] = conf_rgb

    Image.fromarray(img_large).save(os.path.join(OUT, f'heatmap_z{z:.1f}.png'))
    Image.fromarray(conf_large).save(os.path.join(OUT, f'confidence_z{z:.1f}.png'))
    print(f'  z={z:.1f}: saved heatmap + confidence ({out_h}×{out_w})')

# Also save a composite strip (all levels in one row)
strip_w = W * SCALE * num_z
strip = Image.new('RGB', (strip_w, out_h))
for iz, z in enumerate(z_levels):
    im = Image.open(os.path.join(OUT, f'heatmap_z{z:.1f}.png'))
    strip.paste(im, (iz * W * SCALE, 0))
strip.save(os.path.join(OUT, 'heatmap_strip.png'))
print(f'\nSaved {num_z} heatmaps + composite strip')

# Generate side-view SVG of robot arm at z-level
def pose_to_side_view_points(pose):
    """Extract (x, z) points from a pose's joint positions (MuJoCo Z-up → side view XZ)."""
    joints = pose['joints']
    points = [(j['pos'][0], j['pos'][2]) for j in joints]
    return points

def gen_all_pose_svgs(poses_path, z_slices, out_dir):
    """Generate one SVG per pose, named pose_<name>.svg."""
    with open(poses_path) as f:
        poses = json.load(f)
    
    svg_w, svg_h = 500, 320
    margin = 40
    plot_w = svg_w - 2*margin
    plot_h = svg_h - 2*margin
    
    # Find global bounds across all poses
    all_points = []
    for name, pose in poses.items():
        pts = pose_to_side_view_points(pose)
        all_points.extend(pts)
    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    x_min, x_max = min(xs + [-0.1]) - 0.05, max(xs + [0.1]) + 0.05
    y_min, y_max = -0.05, max(ys + [0.2]) + 0.05
    
    def to_svg(x, y):
        sx = margin + (x - x_min) / (x_max - x_min) * plot_w
        sy = svg_h - margin - (y - y_min) / (y_max - y_min) * plot_h
        return sx, sy
    
    labels = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6']
    expert_colors_hex = ['#1e90ff', '#f46d43', '#66bd63', '#d53e4f']
    
    for name, pose in poses.items():
        points = pose_to_side_view_points(pose)
        lines = []
        lines.append(f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">')
        lines.append(f'<rect width="{svg_w}" height="{svg_h}" fill="#0d1117" rx="8"/>')
        
        # Grid
        for i in range(5):
            gy = y_min + (y_max - y_min) * i / 4
            _, sy = to_svg(0, gy)
            lines.append(f'<line x1="{margin}" y1="{sy}" x2="{svg_w-margin}" y2="{sy}" stroke="#1a2030" stroke-width="1"/>')
        
        # Z-level gating planes
        for zi, z in enumerate(z_slices):
            z_min_svg, z_max_svg = margin, svg_w - margin
            _, zy = to_svg(0, z)
            if z < y_min or z > y_max:
                continue
            lines.append(f'<line x1="{z_min_svg}" y1="{zy}" x2="{z_max_svg}" y2="{zy}" stroke="#58a6ff44" stroke-width="2" stroke-dasharray="4,3"/>')
            lines.append(f'<text x="{z_max_svg - 4}" y="{zy - 4}" fill="#58a6ff66" font-size="9" text-anchor="end">z={z:.1f}</text>')
        
        # Robot arm segments
        for i in range(len(points) - 1):
            x1, y1 = to_svg(points[i][0], points[i][1])
            x2, y2 = to_svg(points[i+1][0], points[i+1][1])
            if abs(x1-x2) < 2 and abs(y1-y2) < 2:
                continue
            thickness = 8 if i < 4 else 5
            lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1e90ff" stroke-width="{thickness}" stroke-linecap="round"/>')
        
        # Joint circles
        seen_positions = set()
        for i, (px, py) in enumerate(points):
            key = round(px, 4), round(py, 4)
            if key in seen_positions:
                continue
            seen_positions.add(key)
            sx, sy = to_svg(px, py)
            if i == 0 or i > 7:
                continue
            r = 4 if i < 6 else 3
            color = '#ccc' if i < 7 else '#ff4444'
            lines.append(f'<circle cx="{sx}" cy="{sy}" r="{r}" fill="{color}"/>')
        
        # Joint labels
        li = 0
        seen_labels = set()
        for i in range(1, min(len(points), 8)):
            px, py = points[i]
            key = round(px, 4), round(py, 4)
            if key in seen_labels:
                continue
            seen_labels.add(key)
            if li < len(labels):
                sx, sy = to_svg(px, py)
                lines.append(f'<text x="{sx}" y="{sy - 10}" fill="#8b949e" font-size="8" text-anchor="middle">{labels[li]}</text>')
                li += 1
        
        # Base / EE labels
        bx, by = to_svg(0, 0)
        lines.append(f'<text x="{bx}" y="{by - 8}" fill="#8b949e" font-size="8" text-anchor="middle">Base</text>')
        ex, ey = to_svg(points[-1][0], points[-1][1])
        lines.append(f'<text x="{ex}" y="{ey - 10}" fill="#ff4444" font-size="8" text-anchor="middle">EE</text>')
        
        lines.append(f'<text x="{svg_w//2}" y="{svg_h - 4}" fill="#8b949e" font-size="10" text-anchor="middle">X (m)</text>')
        lines.append(f'<text x="{12}" y="{svg_h//2}" fill="#8b949e" font-size="10" text-anchor="middle" transform="rotate(-90,12,{svg_h//2})">Y (m)</text>')
        lines.append('</svg>')
        
        safe_name = name.replace(' ', '_')
        out_path = os.path.join(out_dir, f'pose_{safe_name}.svg')
        with open(out_path, 'w') as f:
            f.write('\n'.join(lines))
        print(f'  Saved pose {name} → {out_path}')
    
    print(f'Generated {len(poses)} pose SVGs')


def gen_robot_side_svg(poses_path, z_slices, out_path):
    """Generate an SVG showing the robot arm from the side with gating planes."""
    with open(poses_path) as f:
        poses = json.load(f)
    
    # Use 'reach' pose
    reach = poses.get('reach', list(poses.values())[0])
    joints = reach['joints']
    
    # Extract positions, swap for Three.js (x, z, y) → side view = XZ plane
    # Side view: look along Z axis, see XY plane
    # We want a 2D view: X horizontal, Y vertical
    points = [(j['pos'][0], j['pos'][2]) for j in joints]  # (x, y_mujoco_z) for side view
    
    svg_w, svg_h = 500, 320
    margin = 40
    plot_w = svg_w - 2*margin
    plot_h = svg_h - 2*margin
    
    # Find bounds
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs + [-0.1]) - 0.05, max(xs + [0.1]) + 0.05
    y_min, y_max = -0.05, max(ys + [0.2]) + 0.05
    
    def to_svg(x, y):
        sx = margin + (x - x_min) / (x_max - x_min) * plot_w
        sy = svg_h - margin - (y - y_min) / (y_max - y_min) * plot_h
        return sx, sy
    
    lines = []
    lines.append(f'<svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}" xmlns="http://www.w3.org/2000/svg">')
    lines.append(f'<rect width="{svg_w}" height="{svg_h}" fill="#0d1117" rx="8"/>')
    
    # Grid
    for i in range(5):
        gy = y_min + (y_max - y_min) * i / 4
        _, sy = to_svg(0, gy)
        lines.append(f'<line x1="{margin}" y1="{sy}" x2="{svg_w-margin}" y2="{sy}" stroke="#1a2030" stroke-width="1"/>')
    
    # Z-level gating planes (horizontal lines at each z-level)
    expert_colors_hex = ['#1e90ff', '#f46d43', '#66bd63', '#d53e4f']
    for zi, z in enumerate(z_slices):
        z_min_svg, z_max_svg = margin, svg_w - margin
        _, zy = to_svg(0, z)
        # Check if within bounds
        if z < y_min or z > y_max:
            continue
        lines.append(f'<line x1="{z_min_svg}" y1="{zy}" x2="{z_max_svg}" y2="{zy}" stroke="#58a6ff44" stroke-width="2" stroke-dasharray="4,3"/>')
        lines.append(f'<text x="{z_max_svg - 4}" y="{zy - 4}" fill="#58a6ff66" font-size="9" text-anchor="end">z={z:.1f}</text>')
    
    # Robot arm (capsules between consecutive joint positions)
    for i in range(len(points) - 1):
        x1, y1 = to_svg(points[i][0], points[i][1])
        x2, y2 = to_svg(points[i+1][0], points[i+1][1])
        # Skip zero-length segments
        if abs(x1-x2) < 2 and abs(y1-y2) < 2:
            continue
        thickness = 8 if i < 4 else 5
        lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1e90ff" stroke-width="{thickness}" stroke-linecap="round"/>')
    
    # Joint circles
    for i, (px, py) in enumerate(points):
        sx, sy = to_svg(px, py)
        r = 4 if 0 < i < 5 else 3
        color = '#ccc' if i < 7 else '#ff4444'
        if i == 0:
            continue  # base
        # Skip duplicates
        if i > 0 and abs(points[i][0]-points[i-1][0]) < 1e-6 and abs(points[i][1]-points[i-1][1]) < 1e-6:
            continue
        lines.append(f'<circle cx="{sx}" cy="{sy}" r="{r}" fill="{color}"/>')
    
    # Joint labels
    labels = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6']
    li = 0
    seen_positions = set()
    for i in range(1, len(points)):
        px, py = points[i]
        key = round(px, 4), round(py, 4)
        if key in seen_positions and i < 7:
            continue
        seen_positions.add(key)
        if li < len(labels):
            sx, sy = to_svg(px, py)
            lines.append(f'<text x="{sx}" y="{sy - 10}" fill="#8b949e" font-size="8" text-anchor="middle">{labels[li]}</text>')
            li += 1
    
    # Base label
    bx, by = to_svg(0, 0)
    lines.append(f'<text x="{bx}" y="{by - 8}" fill="#8b949e" font-size="8" text-anchor="middle">Base</text>')
    
    # EE label
    ex, ey = to_svg(points[-1][0], points[-1][1])
    lines.append(f'<text x="{ex}" y="{ey - 10}" fill="#ff4444" font-size="8" text-anchor="middle">EE</text>')
    
    # Axis labels
    lines.append(f'<text x="{svg_w//2}" y="{svg_h - 4}" fill="#8b949e" font-size="10" text-anchor="middle">X (m)</text>')
    lines.append(f'<text x="{12}" y="{svg_h//2}" fill="#8b949e" font-size="10" text-anchor="middle" transform="rotate(-90,12,{svg_h//2})">Y (m)</text>')
    
    lines.append('</svg>')
    
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'Saved {out_path}')

poses_path = os.path.join(os.path.dirname(__file__), 'visualizations', 'robot_poses.json')

# Generate individual pose SVGs
print('\n=== Generating per-pose SVGs ===')
gen_all_pose_svgs(poses_path, z_levels, OUT)

# Generate the combined reference SVG (uses reach pose)
gen_robot_side_svg(poses_path, z_levels, os.path.join(OUT, 'robot_side_view.svg'))

print('\nDone! Generated files:')
for f in sorted(os.listdir(OUT)):
    if any(f.endswith(ext) for ext in ['.png', '.svg']):
        sz = os.path.getsize(os.path.join(OUT, f))
        print(f'  {f}: {sz/1024:.1f} KB')
