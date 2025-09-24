import matplotlib.pyplot as plt
import numpy as np

def render_point_cloud_matplotlib(points, sample=10000):
    """
    Render an N,6 point cloud with Matplotlib.
    - points: np.ndarray of shape (N,6) with (X,Y,Z,R,G,B)
    - sample: downsample size for large clouds
    """
    # Downsample if too many points
    if points.shape[0] > sample:
        idx = np.random.choice(points.shape[0], sample, replace=False)
        points = points[idx]

    X, Y, Z = points[:, 0], points[:, 1], points[:, 2]
    R, G, B = points[:, 3], points[:, 4], points[:, 5]
    colors = np.stack([R, G, B], axis=1) / 255.0  # normalize for matplotlib

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(X, Y, Z, c=colors, s=0.5)  # s = marker size
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Point Cloud")

    plt.show()


def main():
    points = np.load("out/point_cloud.npy")  # Load your point cloud here
    render_point_cloud_matplotlib(points)
    return points

if __name__ == "__main__":
    main()