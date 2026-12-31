"""
Bước 4: Đọc và trực quan hóa 6 camera surround, LIDAR_TOP (BEV theo độ cao z & intensity),
và RADAR_FRONT (kèm vector vận tốc đã bù chuyển động ego) cho 1 keyframe của scene 0.
"""
import os
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
EVIDENCE_DIR = ROOT / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    sample = nusc.get("sample", scene["first_sample_token"])

    # 1. Lưới 6 camera surround (2x3)
    cam_order = [
        "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.2))
    for ax, cam in zip(axes.ravel(), cam_order):
        sd = nusc.get("sample_data", sample["data"][cam])
        img_path = DATA_DIR / sd["filename"]
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f"{cam} ({img.shape[1]}x{img.shape[0]})", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"nuScenes v1.0-mini — {scene['name']} (6 Camera Surround, Keyframe 0)", fontsize=12)
    fig.tight_layout()
    cam_out = EVIDENCE_DIR / "02a_cameras_6view.png"
    fig.savefig(cam_out, dpi=130)
    plt.close(fig)
    print(f"Saved: {cam_out}")

    # 2. LIDAR_TOP (.pcd.bin): BEV theo độ cao z và theo cường độ phản xạ intensity
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_path = DATA_DIR / lidar_sd["filename"]
    pts = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 5)
    x, y, z, intensity, ring = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 4]
    print(f"LIDAR_TOP: {pts.shape[0]} points, z=[{z.min():.2f}, {z.max():.2f}] m, "
          f"intensity=[{intensity.min():.1f}, {intensity.max():.1f}], rings={int(ring.min())}..{int(ring.max())}")

    mask = (np.abs(x) < 50) & (np.abs(y) < 50)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))

    sc0 = axes[0].scatter(x[mask], y[mask], c=np.clip(z[mask], -2.5, 4.0), s=0.4, cmap="viridis")
    axes[0].set_title("LIDAR_TOP BEV — tô màu theo độ cao z (m)\n(lưu ý trục nuScenes: X-Phải, Y-Trước)")
    axes[0].set_xlabel("X (m) — Right")
    axes[0].set_ylabel("Y (m) — Forward")
    axes[0].set_aspect("equal")
    axes[0].scatter([0], [0], c="red", s=40, marker="^", label="LIDAR_TOP")
    axes[0].legend(loc="upper right")
    fig.colorbar(sc0, ax=axes[0], shrink=0.8, label="z (m)")

    sc1 = axes[1].scatter(x[mask], y[mask], c=np.clip(intensity[mask], 0, 100), s=0.4, cmap="inferno")
    axes[1].set_title("LIDAR_TOP BEV — tô màu theo intensity\n(vạch sơn thường phản xạ cao hơn nhựa đường)")
    axes[1].set_xlabel("X (m) — Right")
    axes[1].set_ylabel("Y (m) — Forward")
    axes[1].set_aspect("equal")
    axes[1].scatter([0], [0], c="cyan", s=40, marker="^", label="LIDAR_TOP")
    axes[1].legend(loc="upper right")
    fig.colorbar(sc1, ax=axes[1], shrink=0.8, label="intensity")

    fig.tight_layout()
    lidar_out = EVIDENCE_DIR / "02b_lidar_bev.png"
    fig.savefig(lidar_out, dpi=140)
    plt.close(fig)
    print(f"Saved: {lidar_out}")

    # 3. RADAR_FRONT (.pcd): vị trí + vector vận tốc đã bù chuyển động ego (vx_comp, vy_comp)
    radar_sd = nusc.get("sample_data", sample["data"]["RADAR_FRONT"])
    radar_path = DATA_DIR / radar_sd["filename"]
    rpc = RadarPointCloud.from_file(str(radar_path))
    rx, ry = rpc.points[0, :], rpc.points[1, :]
    vx, vy = rpc.points[8, :], rpc.points[9, :]
    rcs = rpc.points[5, :]
    print(f"RADAR_FRONT: {rpc.nbr_points()} filtered points (from raw file)")

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(ry, rx, c=rcs, s=35, cmap="plasma", edgecolors="k", linewidths=0.3)
    ax.quiver(ry, rx, vy, vx, angles="xy", scale_units="xy", scale=1.0, width=0.004, color="black", alpha=0.7)
    ax.set_title("RADAR_FRONT — vị trí điểm, RCS và vận tốc bù chuyển động ego")
    ax.set_xlabel("Y (m) — Left")
    ax.set_ylabel("X (m) — Forward")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="RCS (dBsm)")
    fig.tight_layout()
    radar_out = EVIDENCE_DIR / "02c_radar_front.png"
    fig.savefig(radar_out, dpi=130)
    plt.close(fig)
    print(f"Saved: {radar_out}")


if __name__ == "__main__":
    main()
