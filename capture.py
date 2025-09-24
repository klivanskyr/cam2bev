import argparse
import pyrealsense2 as rs
import numpy as np
import cv2
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./out", type=str)
    return parser.parse_args()

def save_intrinsics_and_extrinsics(profile, output_dir):
    depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth_intr = depth_stream.get_intrinsics()
    color_intr = color_stream.get_intrinsics()
    extr = depth_stream.get_extrinsics_to(color_stream)

    # Save intrinsics as 3x3 camera matrix and 1x5 distortion coeffs
    depth_K = np.array([
        [depth_intr.fx, 0, depth_intr.ppx],
        [0, depth_intr.fy, depth_intr.ppy],
        [0, 0, 1]
    ], dtype=np.float32)
    depth_dist = np.array(depth_intr.coeffs, dtype=np.float32)

    color_K = np.array([
        [color_intr.fx, 0, color_intr.ppx],
        [0, color_intr.fy, color_intr.ppy],
        [0, 0, 1]
    ], dtype=np.float32)
    color_dist = np.array(color_intr.coeffs, dtype=np.float32)

    # Save extrinsics as rotation (3x3) and translation (3,)
    rot = np.array(extr.rotation, dtype=np.float32).reshape(3, 3)
    trans = np.array(extr.translation, dtype=np.float32)

    np.save(os.path.join(output_dir, "depth_intrinsics_K.npy"), depth_K)
    np.save(os.path.join(output_dir, "depth_intrinsics_dist.npy"), depth_dist)
    np.save(os.path.join(output_dir, "color_intrinsics_K.npy"), color_K)
    np.save(os.path.join(output_dir, "color_intrinsics_dist.npy"), color_dist)
    np.save(os.path.join(output_dir, "extrinsics_rotation.npy"), rot)
    np.save(os.path.join(output_dir, "extrinsics_translation.npy"), trans)

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    profile = pipeline.start(config)
    save_intrinsics_and_extrinsics(profile, args.output_dir)

    # Warm up camera
    align = rs.align(rs.stream.color)  # create align object
    for _ in range(30):
        pipeline.wait_for_frames()

    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)  # align depth to color
    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()

    if not color_frame or not depth_frame:
        raise RuntimeError("Could not capture both color and depth frames.")

    color_image = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())

    rgb_path = os.path.join(args.output_dir, "rgb.png")
    depth_path = os.path.join(args.output_dir, "depth.png")
    depth_vis_path = os.path.join(args.output_dir, "depth_vis.png")

    # normalize depth for visualization
    depth_vis = cv2.convertScaleAbs(depth_image, alpha=0.03)
    depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    cv2.imwrite(depth_vis_path, depth_colored)

    cv2.imwrite(rgb_path, color_image)
    cv2.imwrite(depth_path, depth_image)

    print(f"Saved RGB image to   {rgb_path}")
    print(f"Saved Depth image to {depth_path}")

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    depth_scale_path = os.path.join(args.output_dir, "depth_scale.npy")
    np.save(depth_scale_path, depth_scale)
    print("Depth scale:", depth_scale)

    # Stop pipeline
    pipeline.stop()

    return

if __name__ == "__main__":
    main()