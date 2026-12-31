"""
Bước 7: Ghép một đoạn sweep LIDAR_TOP bằng ego_pose có sẵn để hiểu cách hình thành
3D Base Map (chạy CPU nhẹ, có voxel downsample và xuất .ply để mở bằng Open3D).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
EVIDENCE_DIR = ROOT / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)


def transform_points(pts: np.ndarray, translation, rotation_wxyz) -> np.ndarray:
    R = Quaternion(rotation_wxyz).rotation_matrix
    t = np.array(translation, dtype=np.float64)
    return (R @ pts.T).T + t


def build_map_from_sweeps(nusc: NuScenes, scene: dict, max_sweeps: int = 80, stride: int = 2,
                          voxel_size: float = 0.15, remove_ground_for_viz: bool = False):
    s0 = nusc.get("sample", scene["first_sample_token"])
    tok = s0["data"]["LIDAR_TOP"]

    all_xyz = []
    all_int = []
    first_xyz = None
    origin = None
    count = 0
    used = 0

    while tok != "" and used < max_sweeps:
        sd = nusc.get("sample_data", tok)
        if count % stride == 0:
            raw = np.fromfile(str(DATA_DIR / sd["filename"]), dtype=np.float32).reshape(-1, 5)
            xyz = raw[:, :3]
            inten = raw[:, 3]

            # Lọc NaN, tầm quá gần (thân xe) và tầm quá xa
            dist = np.linalg.norm(xyz[:, :2], axis=1)
            keep = np.isfinite(xyz).all(axis=1) & (dist > 2.2) & (dist < 50.0)
            xyz = xyz[keep]
            inten = inten[keep]

            # LIDAR_TOP -> Ego -> Global
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            xyz_ego = transform_points(xyz, cs["translation"], cs["rotation"])
            xyz_glob = transform_points(xyz_ego, ep["translation"], ep["rotation"])

            if origin is None:
                origin = np.array(ep["translation"], dtype=np.float64)
            xyz_local = (xyz_glob - origin).astype(np.float32)

            if first_xyz is None:
                first_xyz = xyz_local
            all_xyz.append(xyz_local)
            all_int.append(inten)
            used += 1

        tok = sd["next"]
        count += 1

    merged_xyz = np.vstack(all_xyz)
    merged_int = np.concatenate(all_int)
    print(f"Đã ghép {used} sweeps (stride={stride}) -> {len(merged_xyz):,} điểm thô")

    # Voxel downsample bằng Open3D để nhẹ RAM
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(merged_xyz)
    # Gán intensity vào kênh màu xám để lưu kèm trong .ply
    norm_i = np.clip(merged_int / 80.0, 0.0, 1.0)
    pcd.colors = o3d.utility.Vector3dVector(np.stack([norm_i, norm_i, norm_i], axis=1))
    pcd_ds = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"Sau voxel downsample ({voxel_size} m): {len(pcd_ds.points):,} điểm")

    return first_xyz, np.asarray(pcd_ds.points), np.asarray(pcd_ds.colors)[:, 0], pcd_ds, origin


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    single_xyz, map_xyz, map_int, pcd_ds, origin = build_map_from_sweeps(
        nusc, scene, max_sweeps=60, stride=2, voxel_size=0.15
    )

    ply_out = EVIDENCE_DIR / "05_base_map_scene0.ply"
    o3d.io.write_point_cloud(str(ply_out), pcd_ds)
    print(f"Saved 3D Base Map: {ply_out}")

    # So sánh trực quan 1 scan đơn lẻ vs 60 scans đã ghép
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    lim = 45

    m1 = (np.abs(single_xyz[:, 0]) < lim) & (np.abs(single_xyz[:, 1]) < lim)
    axes[0].scatter(single_xyz[m1, 0], single_xyz[m1, 1], c=np.clip(single_xyz[m1, 2], -2, 4), s=0.35, cmap="viridis")
    axes[0].set_title(f"1 scan đơn lẻ\n({m1.sum():,} điểm trong khung ±{lim}m)")
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("X cục bộ (m)"); axes[0].set_ylabel("Y cục bộ (m)")

    m2 = (np.abs(map_xyz[:, 0]) < lim + 15) & (np.abs(map_xyz[:, 1]) < lim + 15)
    axes[1].scatter(map_xyz[m2, 0], map_xyz[m2, 1], c=np.clip(map_xyz[m2, 2], -2, 4), s=0.2, cmap="viridis")
    axes[1].set_title(f"Base Map ghép 60 sweeps (độ cao z)\n({len(map_xyz):,} điểm sau voxel 0.15m)")
    axes[1].set_aspect("equal")
    axes[1].set_xlabel("X cục bộ (m)")

    axes[2].scatter(map_xyz[m2, 0], map_xyz[m2, 1], c=map_int[m2], s=0.2, cmap="inferno")
    axes[2].set_title("Base Map ghép 60 sweeps (intensity)\n(quan sát mặt đường & vạch sơn)")
    axes[2].set_aspect("equal")
    axes[2].set_xlabel("X cục bộ (m)")

    fig.suptitle(f"Minh họa hình thành 3D Base Map bằng ego_pose — {scene['name']}", fontsize=12)
    fig.tight_layout()
    fig_out = EVIDENCE_DIR / "05_base_map_comparison.png"
    fig.savefig(fig_out, dpi=140)
    plt.close(fig)
    print(f"Saved: {fig_out}")


if __name__ == "__main__":
    main()
