"""
Bước 6: Trực quan hóa quỹ đạo xe (ego_pose) và phép chiếu điểm 3D LIDAR_TOP lên ảnh camera
(CAM_FRONT & CAM_BACK) để tự kiểm tra calibration và chuỗi chuyển đổi tọa độ.
"""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
EVIDENCE_DIR = ROOT / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)


def project_lidar_to_camera(nusc: NuScenes, sample: dict, cam_channel: str, color_mode: str = "depth"):
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cam_sd = nusc.get("sample_data", sample["data"][cam_channel])

    pts = np.fromfile(str(DATA_DIR / lidar_sd["filename"]), dtype=np.float32).reshape(-1, 5)
    xyz = pts[:, :3].T          # (3, N) in LIDAR_TOP frame
    intensity = pts[:, 3]

    # 1. LIDAR_TOP -> Ego (at LiDAR timestamp)
    cs_lidar = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    xyz = Quaternion(cs_lidar["rotation"]).rotation_matrix @ xyz + np.array(cs_lidar["translation"])[:, None]

    # 2. Ego -> Global (at LiDAR timestamp)
    pose_lidar = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    xyz = Quaternion(pose_lidar["rotation"]).rotation_matrix @ xyz + np.array(pose_lidar["translation"])[:, None]

    # 3. Global -> Ego (at Camera timestamp)
    pose_cam = nusc.get("ego_pose", cam_sd["ego_pose_token"])
    xyz = Quaternion(pose_cam["rotation"]).inverse.rotation_matrix @ (xyz - np.array(pose_cam["translation"])[:, None])

    # 4. Ego -> Camera optical frame
    cs_cam = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    xyz = Quaternion(cs_cam["rotation"]).inverse.rotation_matrix @ (xyz - np.array(cs_cam["translation"])[:, None])

    depths = xyz[2, :]
    img = cv2.cvtColor(cv2.imread(str(DATA_DIR / cam_sd["filename"])), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # 5. Chiếu phối cảnh qua ma trận nội tại K
    K = np.array(cs_cam["camera_intrinsic"])
    uv = view_points(xyz, K, normalize=True)

    mask = np.ones(depths.shape[0], dtype=bool)
    mask &= depths > 1.0
    mask &= uv[0, :] > 1
    mask &= uv[0, :] < W - 1
    mask &= uv[1, :] > 1
    mask &= uv[1, :] < H - 1

    coloring = depths[mask] if color_mode == "depth" else np.clip(intensity[mask], 0, 80)
    return img, uv[0, mask], uv[1, mask], coloring, mask.sum()


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    s0 = nusc.get("sample", scene["first_sample_token"])

    # 1. Trực quan hóa quỹ đạo ego_pose (duyệt mọi frame 20 Hz của LIDAR_TOP)
    xs, ys, zs, yaws = [], [], [], []
    tok = s0["data"]["LIDAR_TOP"]
    while tok != "":
        sd = nusc.get("sample_data", tok)
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        t = ep["translation"]
        q = Quaternion(ep["rotation"])
        xs.append(t[0]); ys.append(t[1]); zs.append(t[2])
        yaws.append(q.yaw_pitch_roll[0])
        tok = sd["next"]
    xs, ys, zs, yaws = map(np.array, (xs, ys, zs, yaws))
    dist = np.sum(np.hypot(np.diff(xs), np.diff(ys)))
    print(f"Quỹ đạo {scene['name']}: {len(xs)} poses, quãng đường={dist:.1f} m, z min/max={zs.min()}/{zs.max()}")

    fig, ax = plt.subplots(figsize=(8, 7))
    sc = ax.scatter(xs, ys, c=np.arange(len(xs)), cmap="turbo", s=12)
    step = max(1, len(xs) // 20)
    ax.quiver(xs[::step], ys[::step], np.cos(yaws[::step]), np.sin(yaws[::step]),
              scale=18, width=0.004, color="black", label="Heading")
    ax.scatter([xs[0]], [ys[0]], c="lime", s=90, edgecolors="k", zorder=5, label="Start")
    ax.scatter([xs[-1]], [ys[-1]], c="red", s=90, edgecolors="k", zorder=5, label="End")
    ax.set_title(f"Quỹ đạo ego_pose — {scene['name']} ({dist:.1f} m, z={zs[0]:.1f})")
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="Chỉ số sweep (20 Hz)")
    fig.tight_layout()
    traj_out = EVIDENCE_DIR / "04a_ego_trajectory.png"
    fig.savefig(traj_out, dpi=130)
    plt.close(fig)
    print(f"Saved: {traj_out}")

    # 2. Chiếu LiDAR lên ảnh CAM_FRONT và CAM_BACK
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    for ax, ch in zip(axes, ["CAM_FRONT", "CAM_BACK"]):
        img, u, v, color, n_pts = project_lidar_to_camera(nusc, s0, ch, color_mode="depth")
        ax.imshow(img)
        sc = ax.scatter(u, v, c=np.clip(color, 1, 60), s=1.5, cmap="jet_r", alpha=0.8)
        ax.set_title(f"Chiếu LIDAR_TOP lên {ch} — {n_pts} điểm (màu theo khoảng cách m)")
        ax.axis("off")
        fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01, label="Depth (m)")
    fig.tight_layout()
    proj_out = EVIDENCE_DIR / "04b_lidar_to_camera_projection.png"
    fig.savefig(proj_out, dpi=140)
    plt.close(fig)
    print(f"Saved: {proj_out}")


if __name__ == "__main__":
    main()
