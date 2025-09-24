import argparse
import cv2
import numpy as np
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="./out")
    parser.add_argument("--output_dir", type=str, default="./out")
    return parser.parse_args()

def load_images_and_matrices(input_dir):
    rgb_path = os.path.join(input_dir, "rgb.png")
    depth_path = os.path.join(input_dir, "depth.png")
    depth_scale_path = os.path.join(input_dir, "depth_scale.npy")

    if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
        raise FileNotFoundError("RGB or Depth image not found in the specified directory.")

    color_image = cv2.imread(rgb_path) # BGR format
    depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    if color_image is None or depth_image is None:
        raise ValueError("Failed to load images. Please check the files.")

    # Load intrinsics
    intrinsics = {}
    intrinsics["color"] = np.load(os.path.join(input_dir, "color_intrinsics_K.npy"))
    intrinsics["depth"] = np.load(os.path.join(input_dir, "depth_intrinsics_K.npy"))

    # Load extrinsics (rotation + translation)
    extrinsics = {}
    extrinsics["R"] = np.load(os.path.join(input_dir, "extrinsics_rotation.npy"))
    extrinsics["t"] = np.load(os.path.join(input_dir, "extrinsics_translation.npy"))

    # Load depth scale if available
    depth_scale = np.load(depth_scale_path).item()
    print("Loaded depth scale from file:", depth_scale)

    return color_image, depth_image, intrinsics, extrinsics, depth_scale

def lift_to_point_cloud(output_dir, color_image, depth_image, intrinsics, depth_scale):
    # Use color intrinsics since depth is aligned to color
    fx = intrinsics["color"][0, 0]
    fy = intrinsics["color"][1, 1]
    cx = intrinsics["color"][0, 2]
    cy = intrinsics["color"][1, 2]

    H, W = depth_image.shape
    points = []

    for v in range(H):
        for u in range(W):
            Z = depth_image[v, u] * depth_scale
            if Z <= 0:
                continue

            # Backproject to 3D (in color camera coordinates)
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy

            # Get color
            B, G, R = color_image[v, u]  # OpenCV is BGR
            points.append((X, Y, Z, R, G, B))

    points = np.array(points, dtype=np.float32)
    np.save(os.path.join(output_dir, "point_cloud.npy"), points)
    print(f"Saved aligned point cloud with {points.shape[0]} points")
    return points

def point_cloud_to_bev_occupancy(point_cloud, output_dir, res=0.002, bin_height=0.05):
    X, Y, Z = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
    R, G, B = point_cloud[:, 3], point_cloud[:, 4], point_cloud[:, 5]

    # Bounds
    xlim = (np.percentile(X, 1), np.percentile(X, 99))
    ylim = (np.percentile(Y, 1), np.percentile(Y, 99))
    zmin, zmax = np.min(Z), np.max(Z)

    bev_W = int((xlim[1] - xlim[0]) / res)
    bev_H = int((ylim[1] - ylim[0]) / res)
    BINS = int(np.ceil((zmax - zmin) / bin_height))

    occupancy = np.zeros((bev_H, bev_W, BINS), dtype=np.uint8)
    counts    = np.zeros((bev_H, bev_W, BINS), dtype=np.int32)
    colors    = np.zeros((bev_H, bev_W, BINS, 3), dtype=np.float32)

    # Project X,Y,Z into grid
    ix = ((X - xlim[0]) / res).astype(int)
    iy = ((Y - ylim[0]) / res).astype(int)
    iz = ((Z - zmin) / bin_height).astype(int)

    # Mask inside bounds
    mask = (ix >= 0) & (ix < bev_W) & (iy >= 0) & (iy < bev_H) & (iz >= 0) & (iz < BINS)
    ix, iy, iz, R, G, B = ix[mask], iy[mask], iz[mask], R[mask], G[mask], B[mask]

    # Fill bins
    for x, y, zbin, r, g, b in zip(ix, iy, iz, R, G, B):
        occupancy[y, x, zbin] = 1
        counts[y, x, zbin]   += 1
        n = counts[y, x, zbin]
        colors[y, x, zbin] += (np.array([r, g, b], dtype=np.float32) - colors[y, x, zbin]) / n

    # Collapse to 2D views
    density_map = np.sum(occupancy, axis=2)  # number of occupied bins
    top_bin     = np.argmax(occupancy[:, :, ::-1], axis=2)  # index of top non-empty bin
    top_rgb     = np.zeros((bev_H, bev_W, 3), dtype=np.uint8)
    height_map  = np.zeros((bev_H, bev_W), dtype=np.float32)

    for y in range(bev_H):
        for x in range(bev_W):
            if density_map[y, x] > 0:
                zbin = BINS - 1 - top_bin[y, x]  # reverse because of ::-1
                top_rgb[y, x] = colors[y, x, zbin]
                height_map[y, x] = zmin + zbin * bin_height

    # Normalize height map for visualization
    if np.max(height_map) > np.min(height_map):
        height_vis = ((height_map - np.min(height_map)) /
                      (np.max(height_map) - np.min(height_map)) * 255).astype(np.uint8)
    else:
        height_vis = np.zeros_like(height_map, dtype=np.uint8)

    # Save outputs
    np.save(os.path.join(output_dir, "occupancy.npy"), occupancy)
    np.save(os.path.join(output_dir, "colors.npy"), colors)      # keep float precision
    np.save(os.path.join(output_dir, "height_map.npy"), height_map)

    cv2.imwrite(os.path.join(output_dir, "top_rgb.png"), cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_dir, "density_map.png"), (density_map / density_map.max() * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(output_dir, "height_map.png"), height_vis)

    print(f"Saved occupancy, RGB, density, and height maps to {output_dir}")
    return occupancy, colors, density_map, top_rgb, height_map

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    color_image, depth_image, intrinsics, extrinsics, depth_scale = load_images_and_matrices(args.input_dir)
    point_cloud = lift_to_point_cloud(args.output_dir, color_image, depth_image, intrinsics, depth_scale)
    occupancy, colors, density_map, top_rgb, height_map = point_cloud_to_bev_occupancy(point_cloud, args.output_dir)

if __name__ == "__main__":
    main()