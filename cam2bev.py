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

def point_cloud_to_bev(point_cloud, output_dir, res=0.002):
    X, Y, Z = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
    R, G, B = point_cloud[:, 3], point_cloud[:, 4], point_cloud[:, 5]

    # Auto bounds if not given
    xlim = (np.percentile(X, 1), np.percentile(X, 99))
    ylim = (np.percentile(Y, 1), np.percentile(Y, 99))

    bev_W = int((xlim[1] - xlim[0]) / res)
    bev_H = int((ylim[1] - ylim[0]) / res)

    bev_rgb = np.zeros((bev_H, bev_W, 3), dtype=np.uint8)
    bev_height = np.zeros((bev_H, bev_W), dtype=np.float32)

    # Project X,Y into BEV grid
    ix = ((X - xlim[0]) / res).astype(int)
    iy = ((Y - ylim[0]) / res).astype(int)

    # Crop
    crop_mask = (ix >= 0) & (ix < bev_W) & (iy >= 0) & (iy < bev_H)
    ix, iy, Z, R, G, B = ix[crop_mask], iy[crop_mask], Z[crop_mask], R[crop_mask], G[crop_mask], B[crop_mask]

    # Fill maps
    bev_rgb[iy, ix] = np.stack([R, G, B], axis=1)
    bev_height[iy, ix] = Z

    counts = np.zeros((bev_H, bev_W), dtype=np.int32)
    for i in range(len(ix)):
        counts[iy[i], ix[i]] += 1

    # normalize counts for visualization
    counts = (counts / np.max(counts) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "bev_overlap_count.png"),
            (np.clip(counts, 0, 255)).astype(np.uint8))
    
    # Store points per cell for potential further processing
    from collections import defaultdict
    cell_points = defaultdict(list)
    for i in range(len(ix)):
        cell_points[(iy[i], ix[i])].append((R[i], G[i], B[i], Z[i]))

    # cell points has shape (H, W) -> list of (R,G,B,Z)
    overlaps = {k:v for k,v in cell_points.items() if len(v) > 1}
    print("Found", len(overlaps), "cells with overlaps")

    # Normalize height for visualization
    if np.max(Z) > np.min(Z):
        bev_height_vis = (bev_height - np.min(Z)) / (np.max(Z) - np.min(Z))
        bev_height_vis = (bev_height_vis * 255).astype(np.uint8)
    else:
        bev_height_vis = bev_height.astype(np.uint8)

    cv2.imwrite(os.path.join(output_dir, "bev_rgb.png"), cv2.cvtColor(bev_rgb, cv2.COLOR_BGR2RGB))
    cv2.imwrite(os.path.join(output_dir, "bev_height.png"), bev_height_vis)

    print(f"Saved BEV RGB and height maps to {output_dir}")
    return bev_rgb, bev_height

def point_cloud_to_occupancy(point_cloud, output_dir, res=0.001, bins=10):
    # Similar to point_cloud_to_bev but creates an occupancy grid
    X, Y, Z = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
    R, G, B = point_cloud[:, 3], point_cloud[:, 4], point_cloud[:, 5]

    # Auto bounds if not given
    xlim = (np.percentile(X, 1), np.percentile(X, 99))
    ylim = (np.percentile(Y, 1), np.percentile(Y, 99))

    bev_W = int((xlim[1] - xlim[0]) / res)
    bev_H = int((ylim[1] - ylim[0]) / res)

    occupancy_grid = np.zeros((bev_H, bev_W, bins, 4), dtype=np.uint8) # 0: free, [R,G,B, height]: occupied

    # Project X,Y into BEV grid
    ix = ((X - xlim[0]) / res).astype(int)
    iy = ((Y - ylim[0]) / res).astype(int)

    # Crop
    crop_mask = (ix >= 0) & (ix < bev_W) & (iy >= 0) & (iy < bev_H)
    ix, iy, Z, R, G, B = ix[crop_mask], iy[crop_mask], Z[crop_mask], R[crop_mask], G[crop_mask], B[crop_mask]

    # Fill boolean map
    # get the height of 1 bin in meters
    bin_height = (np.max(Z) - np.min(Z)) / bins
    indices = (Z // bin_height).astype(int)
    indices[indices >= bins] = bins - 1  # Clamp to max bin
    occupancy_grid[iy, ix, indices] = np.stack([R, G, B, Z], axis=1)

    # Make the height map
    heights = np.max(occupancy_grid[:, :, :, 3], axis=2) # Get max height per cell
    cv2.imwrite(os.path.join(output_dir, "occupancy_height.png"), heights)

    # Make a map that gives count of non-empty bins per cell
    occupancy_count = np.sum(np.any(occupancy_grid[:, :, :, :3] > 0, axis=3), axis=2)
    cv2.imwrite(os.path.join(output_dir, "occupancy_count.png"), (occupancy_count / bins * 255).astype(np.uint8))

    print(f"Saved occupancy grids to {output_dir}")
   
    return heights, occupancy_count

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    color_image, depth_image, intrinsics, extrinsics, depth_scale = load_images_and_matrices(args.input_dir)

    # Check depth range
    print(f"Depth image range: min={np.min(depth_image)}, max={np.max(depth_image)}")


    # Lift to 3D point cloud
    point_cloud = lift_to_point_cloud(args.output_dir, color_image, depth_image, intrinsics, depth_scale)

    # Check point cloud stats
    print("Point cloud shape:", point_cloud.shape)
    print("X range:", point_cloud[:,0].min(), point_cloud[:,0].max())
    print("Y range:", point_cloud[:,1].min(), point_cloud[:,1].max())
    print("Z range:", point_cloud[:,2].min(), point_cloud[:,2].max())

    # Create occupancy grid
    height_map, occupancy_count_map = point_cloud_to_occupancy(point_cloud, args.output_dir)

    # Project to BEV
    bev_rgb, bev_height = point_cloud_to_bev(point_cloud, args.output_dir)

    # Save BEV images
    # cv2.imwrite(os.path.join(args.output_dir, "bev_rgb.png"), bev_rgb)
    # cv2.imwrite(os.path.join(args.output_dir, "bev_height.png"), bev_height)
    print(f"Saved BEV RGB and Height images to {args.output_dir}")
    return 

if __name__ == "__main__":
    main()
