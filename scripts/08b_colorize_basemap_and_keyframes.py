"""
Bổ sung dữ liệu hình ảnh thật (6 Camera gốc của nuScenes) vào Base Map 3D SLAM:
1. Chiếu toàn bộ điểm 3D Base Map (SLAM Dual-Res 0.05m/0.15m và Ref) lên ảnh của 6 camera gốc
   qua toàn bộ 39 keyframes của scene-0061 bằng chuỗi hiệu chuẩn chính xác:
     Global/SLAM -> Ego(t_cam) -> Camera optical frame -> Intrinsic K
   - Nội suy pose 6-DoF SLAM theo đúng timestamp từng camera (SLERP quaternion + linear translation)
     để khớp hình học tuyệt đối với bản đồ SLAM 3D.
   - Áp dụng Z-buffer thô (4x4 px) tránh lem màu xuyên tường/cây.
   - Che vùng 2D bounding box của vật thể động (xe/người đang di chuyển) khi điểm nằm phía sau
     để tránh in bóng màu xe lên mặt đường tĩnh.
   - Trộn có trọng số theo khoảng cách + độ gần tâm ảnh để màu sắc nét, mịn chuyển tiếp.
2. Lưu:
   - evidence/08_base_map_slam_rgb_scene0061.ply (đám mây điểm 3D có màu RGB thực mở được bằng Open3D/CloudCompare)
   - Cập nhật evidence/08_viewer_payload.npz (bổ sung slam_rgb, slam_rgb_valid, ref_rgb, ref_rgb_valid)
   - evidence/08_keyframes_media.json (39 keyframes: pose cục bộ, yaw, timestamp, ảnh CAM_FRONT & lưới 6-Camera nén JPEG)
   - evidence/08d_basemap_rgb_and_keyframes.png (ảnh kiểm chứng trực quan RGB Base Map vs ảnh gốc)
"""
import base64
import json
import time
from io import BytesIO
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
EVIDENCE_DIR = ROOT / "evidence"

CAM_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def make_T(translation, rotation_wxyz) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Quaternion(rotation_wxyz).rotation_matrix
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def load_tum_poses(path: Path):
    """Đọc file pose chuẩn TUM: timestamp tx ty tz qx qy qz qw -> (ts_us, translations, quats_wxyz)."""
    ts_list, t_list, q_list = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            ts_list.append(float(parts[0]) * 1e6)
            t_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            # TUM lưu qx qy qz qw -> pyquaternion dùng (w, x, y, z)
            q_list.append(Quaternion(float(parts[7]), float(parts[4]), float(parts[5]), float(parts[6])))
    return np.array(ts_list, dtype=np.float64), np.array(t_list, dtype=np.float64), q_list


def interp_pose(ts_us: float, ts_arr: np.ndarray, t_arr: np.ndarray, q_list: list) -> np.ndarray:
    """Nội suy pose 6-DoF (tuyến tính vị trí + SLERP góc quay) tại timestamp ts_us."""
    idx = int(np.searchsorted(ts_arr, ts_us))
    if idx <= 0:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = q_list[0].rotation_matrix
        T[:3, 3] = t_arr[0]
        return T
    if idx >= len(ts_arr):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = q_list[-1].rotation_matrix
        T[:3, 3] = t_arr[-1]
        return T
    t0, t1 = ts_arr[idx - 1], ts_arr[idx]
    alpha = float(np.clip((ts_us - t0) / max(1.0, t1 - t0), 0.0, 1.0))
    t_interp = (1.0 - alpha) * t_arr[idx - 1] + alpha * t_arr[idx]
    q_interp = Quaternion.slerp(q_list[idx - 1], q_list[idx], amount=alpha)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = q_interp.rotation_matrix
    T[:3, 3] = t_interp
    return T


def build_dynamic_instance_set(nusc: NuScenes, scene: dict):
    """Lấy tập instance_token của các vật thể động (trùng tiêu chí Script 08)."""
    moving_attrs = {"vehicle.moving", "pedestrian.moving", "cycle.with_rider"}
    tracks = {}
    inst_is_moving = {}
    tok = scene["first_sample_token"]
    while tok != "":
        sample = nusc.get("sample", tok)
        for ann_tok in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_tok)
            itok = ann["instance_token"]
            attr_names = {nusc.get("attribute", a)["name"] for a in ann["attribute_tokens"]}
            if attr_names & moving_attrs:
                inst_is_moving[itok] = True
            tracks.setdefault(itok, []).append((sample["timestamp"], np.array(ann["translation"], dtype=np.float64)))
        tok = sample["next"]
    dyn_set = set()
    for itok, obs in tracks.items():
        obs.sort(key=lambda x: x[0])
        disp = np.linalg.norm(obs[-1][1][:2] - obs[0][1][:2]) if len(obs) >= 2 else 0.0
        if inst_is_moving.get(itok, False) or disp > 0.6:
            dyn_set.add(itok)
    return dyn_set


def box_corners_global(center, size_wlh, rot_wxyz, margin=0.25):
    w, l, h = size_wlh
    dx, dy, dz = 0.5 * l + margin, 0.5 * w + margin, 0.5 * h + margin
    corners = np.array([
        [+dx, +dy, +dz], [+dx, -dy, +dz], [-dx, -dy, +dz], [-dx, +dy, +dz],
        [+dx, +dy, -dz], [+dx, -dy, -dz], [-dx, -dy, -dz], [-dx, +dy, -dz],
    ], dtype=np.float64)
    R = Quaternion(rot_wxyz).rotation_matrix
    return (R @ corners.T).T + np.asarray(center, dtype=np.float64)


def project_color_from_cameras(
    pts_world: np.ndarray,
    inten: np.ndarray,
    nusc: NuScenes,
    samples: list,
    dyn_instances: set,
    pose_mode: str,
    slam_ts: np.ndarray,
    slam_t: np.ndarray,
    slam_q: list,
):
    """Chiếu điểm 3D lên 6 camera của 39 keyframes để tô màu RGB thực (có Z-buffer + lọc bóng vật thể động)."""
    N = len(pts_world)
    rgb_sum = np.zeros((N, 3), dtype=np.float32)
    w_sum = np.zeros(N, dtype=np.float32)
    zbuf_cell = 4  # 4x4 px coarse Z-buffer

    for s_idx, sample in enumerate(samples):
        # Lấy danh sách 3D boxes của các vật thể động trong sample này
        dyn_corners_list = []
        for ann_tok in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_tok)
            if ann["instance_token"] in dyn_instances:
                dyn_corners_list.append(box_corners_global(ann["translation"], ann["size"], ann["rotation"], margin=0.20))

        for ch in CAM_CHANNELS:
            sd = nusc.get("sample_data", sample["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            K = np.array(cs["camera_intrinsic"], dtype=np.float64)
            T_ego_cam = make_T(cs["translation"], cs["rotation"])
            if pose_mode == "slam":
                T_world_ego = interp_pose(float(sd["timestamp"]), slam_ts, slam_t, slam_q)
            else:
                T_world_ego = make_T(ep["translation"], ep["rotation"])

            T_world_cam = T_world_ego @ T_ego_cam
            T_cam_world = np.linalg.inv(T_world_cam)
            cam_pos = T_world_cam[:3, 3]
            R_cw = T_cam_world[:3, :3]
            t_cw = T_cam_world[:3, 3]

            # Lọc nhanh theo bán kính < 36 m quanh camera
            dx = pts_world[:, 0] - cam_pos[0]
            dy = pts_world[:, 1] - cam_pos[1]
            cand_idx = np.flatnonzero((dx * dx + dy * dy) < (36.0 * 36.0))
            if len(cand_idx) == 0:
                continue

            pts_c = (R_cw @ pts_world[cand_idx].T).T + t_cw
            z = pts_c[:, 2]
            in_front = (z > 1.5) & (z < 36.0)
            if not np.any(in_front):
                continue
            cand_idx = cand_idx[in_front]
            pts_c = pts_c[in_front]
            z = z[in_front]

            u = (K[0, 0] * pts_c[:, 0] + K[0, 2] * z) / z
            v = (K[1, 1] * pts_c[:, 1] + K[1, 2] * z) / z

            img_bgr = cv2.imread(str(DATA_DIR / sd["filename"]))
            if img_bgr is None:
                continue
            H, W = img_bgr.shape[:2]

            # Loại nhẹ mép nắp capo nếu có ở đáy ảnh CAM_BACK (v > H - 30)
            v_max_ok = H - 35 if ch == "CAM_BACK" else H - 2
            in_img = (u >= 1.0) & (u < W - 1.0) & (v >= 1.0) & (v < v_max_ok)
            if not np.any(in_img):
                continue
            cand_idx = cand_idx[in_img]
            u = u[in_img]
            v = v[in_img]
            z = z[in_img]

            ui = np.round(u).astype(np.int32)
            vi = np.round(v).astype(np.int32)

            # Lọc che khuất thô bằng Z-buffer (ô 4x4 px): loại các điểm bị tường/cột phía trước chắn
            gz_w = (W + zbuf_cell - 1) // zbuf_cell
            gz_h = (H + zbuf_cell - 1) // zbuf_cell
            cell_id = (vi // zbuf_cell) * gz_w + (ui // zbuf_cell)
            min_z = np.full(gz_w * gz_h, 1e9, dtype=np.float32)
            np.minimum.at(min_z, cell_id, z.astype(np.float32))
            vis = z <= (min_z[cell_id] + 0.75)

            # Tránh tô màu của vật thể động lên điểm nền tĩnh phía sau chúng
            if dyn_corners_list:
                for corners_g in dyn_corners_list:
                    cc = (R_cw @ corners_g.T).T + t_cw
                    valid_c = cc[:, 2] > 0.5
                    if valid_c.sum() < 2:
                        continue
                    cc_v = cc[valid_c]
                    cu = (K[0, 0] * cc_v[:, 0] + K[0, 2] * cc_v[:, 2]) / cc_v[:, 2]
                    cv_ = (K[1, 1] * cc_v[:, 1] + K[1, 2] * cc_v[:, 2]) / cc_v[:, 2]
                    u0, u1 = max(0.0, float(cu.min()) - 6.0), min(float(W), float(cu.max()) + 6.0)
                    v0, v1 = max(0.0, float(cv_.min()) - 6.0), min(float(H), float(cv_.max()) + 6.0)
                    if u1 <= u0 or v1 <= v0:
                        continue
                    box_near_z = float(cc_v[:, 2].min()) - 0.6
                    occluded_by_dyn = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1) & (z >= box_near_z)
                    vis &= ~occluded_by_dyn

            if not np.any(vis):
                continue
            cand_idx = cand_idx[vis]
            ui = ui[vis]
            vi = vi[vis]
            z = z[vis]

            # Lấy màu RGB (OpenCV là BGR -> đảo sang RGB)
            bgr = img_bgr[vi, ui].astype(np.float32)
            rgb = bgr[:, ::-1]

            # Trọng số ưu tiên góc gần camera + gần tâm ảnh
            center_w = 1.0 - 0.45 * (((ui - 0.5 * W) / (0.5 * W)) ** 2)
            dist_w = 1.0 / ((z * z) + 6.0)
            w = (dist_w * center_w).astype(np.float32)

            np.add.at(rgb_sum, cand_idx, rgb * w[:, None])
            np.add.at(w_sum, cand_idx, w)

    valid_rgb = w_sum > 0
    out_rgb = np.zeros((N, 3), dtype=np.uint8)
    out_rgb[valid_rgb] = np.clip(np.round(rgb_sum[valid_rgb] / w_sum[valid_rgb, None]), 0, 255).astype(np.uint8)

    # Điểm ngoài tầm nhìn cả 6 camera (vd: nóc cây cao/rìa xa): tô tông xám nhẹ theo intensity để không bị đen kịt
    if np.any(~valid_rgb):
        gray = np.clip(55.0 + inten[~valid_rgb] * 2.4, 50.0, 210.0).astype(np.uint8)
        out_rgb[~valid_rgb, 0] = (gray * 0.85).astype(np.uint8)
        out_rgb[~valid_rgb, 1] = (gray * 0.90).astype(np.uint8)
        out_rgb[~valid_rgb, 2] = gray

    cov_pct = 100.0 * float(valid_rgb.mean())
    return out_rgb, valid_rgb.astype(np.uint8), cov_pct


def encode_jpeg_b64(img_rgb: np.ndarray, quality: int = 72) -> str:
    pil = Image.fromarray(img_rgb)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_keyframe_media(nusc: NuScenes, samples: list, origin_xy: np.ndarray,
                         slam_ts: np.ndarray, slam_t: np.ndarray, slam_q: list):
    """Tạo gói ảnh thu gọn đồng bộ cho 39 keyframes: CAM_FRONT sắc nét + Lưới 6-Camera 360°."""
    t0_s = samples[0]["timestamp"] * 1e-6
    kf_list = []
    grid_order = [
        ("CAM_FRONT_LEFT", "FL"), ("CAM_FRONT", "FRONT"), ("CAM_FRONT_RIGHT", "FR"),
        ("CAM_BACK_LEFT", "BL"), ("CAM_BACK", "BACK"), ("CAM_BACK_RIGHT", "BR"),
    ]

    for idx, sample in enumerate(samples):
        sd_f = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        T_world_ego = interp_pose(float(sd_f["timestamp"]), slam_ts, slam_t, slam_q)
        pos_local = T_world_ego[:3, 3] - np.array([origin_xy[0], origin_xy[1], 0.0])
        yaw = float(np.arctan2(T_world_ego[1, 0], T_world_ego[0, 0]))

        # Đọc ảnh CAM_FRONT (resize 480x270)
        im_f_bgr = cv2.imread(str(DATA_DIR / sd_f["filename"]))
        im_f_rgb = cv2.cvtColor(cv2.resize(im_f_bgr, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        front_b64 = encode_jpeg_b64(im_f_rgb, quality=72)

        # Dựng lưới 3x2 (6 camera, tổng 720x270 -> mỗi ô 240x135)
        tiles = []
        for ch, label in grid_order:
            sd_c = nusc.get("sample_data", sample["data"][ch])
            bgr = cv2.imread(str(DATA_DIR / sd_c["filename"]))
            tile = cv2.resize(bgr, (240, 135), interpolation=cv2.INTER_AREA)
            # Đảo ngang hàng camera sau để thuận mắt nhìn gương chiếu hậu (tùy chọn giữ nguyên ảnh gốc để trung thực)
            cv2.rectangle(tile, (4, 4), (62, 22), (15, 22, 34), -1)
            cv2.putText(tile, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA)
            tiles.append(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
        row1 = np.hstack(tiles[0:3])
        row2 = np.hstack(tiles[3:6])
        grid_rgb = np.vstack([row1, row2])
        grid_b64 = encode_jpeg_b64(grid_rgb, quality=68)

        kf_list.append({
            "idx": idx,
            "t_rel_s": round(sample["timestamp"] * 1e-6 - t0_s, 2),
            "pos": [round(float(pos_local[0]), 2), round(float(pos_local[1]), 2), round(float(pos_local[2]), 2)],
            "yaw": round(yaw, 4),
            "front_jpg": front_b64,
            "grid6_jpg": grid_b64,
        })
    return kf_list


def main():
    t0 = time.time()
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    print(f"=== TÔ MÀU RGB TỪ 6 CAMERA & TRÍCH XUẤT KEYFRAMES — {scene['name']} ===")

    # Tải payload hiện tại từ Script 08
    payload = dict(np.load(EVIDENCE_DIR / "08_viewer_payload.npz"))
    origin_xy = payload["origin_xy"].astype(np.float64)
    slam_xyz_local = payload["slam_xyz"].astype(np.float64)
    ref_xyz_local = payload["ref_xyz"].astype(np.float64)
    slam_xyz_world = slam_xyz_local + np.array([origin_xy[0], origin_xy[1], 0.0])
    ref_xyz_world = ref_xyz_local + np.array([origin_xy[0], origin_xy[1], 0.0])

    # Đọc poses SLAM 20 Hz để nội suy đúng timestamp từng camera
    slam_ts, slam_t, slam_q = load_tum_poses(EVIDENCE_DIR / "08_poses_slam_scene0061.txt")

    # Thu thập đủ 39 samples (keyframes) của scene-0061
    samples = []
    tok = scene["first_sample_token"]
    while tok != "":
        s = nusc.get("sample", tok)
        samples.append(s)
        tok = s["next"]
    print(f"Số keyframes: {len(samples)} (x 6 camera = {len(samples) * 6} ảnh gốc)")

    dyn_instances = build_dynamic_instance_set(nusc, scene)
    print(f"Đang che vùng ảnh của {len(dyn_instances)} vật thể động khi tô màu...")

    t_c = time.time()
    slam_rgb, slam_rgb_valid, slam_cov = project_color_from_cameras(
        slam_xyz_world, payload["slam_int"], nusc, samples, dyn_instances,
        "slam", slam_ts, slam_t, slam_q
    )
    print(f"  [SLAM Base Map] Tô màu RGB xong trong {time.time() - t_c:.1f}s | Độ phủ 6-camera: {slam_cov:.1f}% ({int(slam_rgb_valid.sum()):,}/{len(slam_rgb):,} điểm)")

    t_r = time.time()
    ref_rgb, ref_rgb_valid, ref_cov = project_color_from_cameras(
        ref_xyz_world, payload["ref_int"], nusc, samples, dyn_instances,
        "ref", slam_ts, slam_t, slam_q
    )
    print(f"  [Ref Base Map]  Tô màu RGB xong trong {time.time() - t_r:.1f}s | Độ phủ 6-camera: {ref_cov:.1f}% ({int(ref_rgb_valid.sum()):,}/{len(ref_rgb):,} điểm)")

    # Xuất file .ply có màu RGB thật
    pcd_rgb = o3d.geometry.PointCloud()
    pcd_rgb.points = o3d.utility.Vector3dVector(slam_xyz_local)
    pcd_rgb.colors = o3d.utility.Vector3dVector(slam_rgb.astype(np.float64) / 255.0)
    ply_out = EVIDENCE_DIR / "08_base_map_slam_rgb_scene0061.ply"
    o3d.io.write_point_cloud(str(ply_out), pcd_rgb)
    print(f"  Đã lưu đám mây điểm 3D có màu thực: {ply_out} ({ply_out.stat().st_size / 1e6:.2f} MB)")

    # Cập nhật payload .npz
    payload["slam_rgb"] = slam_rgb
    payload["slam_rgb_valid"] = slam_rgb_valid
    payload["ref_rgb"] = ref_rgb
    payload["ref_rgb_valid"] = ref_rgb_valid
    np.savez_compressed(EVIDENCE_DIR / "08_viewer_payload.npz", **payload)

    # Trích xuất ảnh keyframe đồng bộ cho viewer HTML
    t_k = time.time()
    kf_list = build_keyframe_media(nusc, samples, origin_xy, slam_ts, slam_t, slam_q)
    kf_path = EVIDENCE_DIR / "08_keyframes_media.json"
    with open(kf_path, "w", encoding="utf-8") as f:
        json.dump(kf_list, f)
    print(f"  Đã trích xuất {len(kf_list)} keyframes (CAM_FRONT + 6-Cam Grid) trong {time.time() - t_k:.1f}s -> {kf_path.stat().st_size / 1e6:.2f} MB")

    # Cập nhật thêm thống kê phủ màu vào metrics json
    metrics_path = EVIDENCE_DIR / "08_slam_metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    metrics["rgb_cameras_used"] = len(samples) * 6
    metrics["rgb_keyframes_embedded"] = len(kf_list)
    metrics["slam_rgb_coverage_pct"] = round(slam_cov, 1)
    metrics["ref_rgb_coverage_pct"] = round(ref_cov, 1)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # Vẽ ảnh kiểm chứng trực quan 08d_basemap_rgb_and_keyframes.png
    extent = payload["extent_local"]
    in_box = (
        (slam_xyz_local[:, 0] >= extent[0]) & (slam_xyz_local[:, 0] <= extent[1]) &
        (slam_xyz_local[:, 1] >= extent[2]) & (slam_xyz_local[:, 1] <= extent[3])
    )
    gnd_ok = in_box & (payload["slam_gnd"] == 1) & (slam_rgb_valid == 1)
    all_ok = in_box & (slam_xyz_local[:, 2] < 8.0) & (slam_rgb_valid == 1)

    fig = plt.figure(figsize=(16, 10), facecolor="#0b0f17")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 1.0], hspace=0.22, wspace=0.14)

    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.set_facecolor("#0b0f17")
    idx_all = np.flatnonzero(all_ok)[::2]
    ax1.scatter(slam_xyz_local[idx_all, 0], slam_xyz_local[idx_all, 1],
                c=slam_rgb[idx_all] / 255.0, s=0.35)
    traj = payload["traj_slam"]
    ax1.plot(traj[:, 0], traj[:, 1], color="#ff7a00", lw=1.6, alpha=0.9, label="Quỹ đạo 3D SLAM")
    ax1.set_title(f"1. Toàn cảnh Base Map 3D SLAM đã tô màu RGB thực từ 6 Camera (phủ {slam_cov:.1f}%)", color="white", fontsize=11.5)
    ax1.set_aspect("equal"); ax1.tick_params(colors="#cbd5e1")
    ax1.set_xlabel("Local X (m)", color="#cbd5e1"); ax1.set_ylabel("Local Y (m)", color="#cbd5e1")

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#0b0f17")
    # Zoom vào đoạn đường có vạch qua đường & vạch kẻ làn
    zm = gnd_ok & (slam_xyz_local[:, 0] > -22) & (slam_xyz_local[:, 0] < 12) & (slam_xyz_local[:, 1] > -65) & (slam_xyz_local[:, 1] < -15)
    ax2.scatter(slam_xyz_local[zm, 0], slam_xyz_local[zm, 1], c=slam_rgb[zm] / 255.0, s=1.4)
    ax2.set_title("2. Zoom mặt đường 0.05m màu RGB thực\n(vạch sơn trắng/vàng & bó vỉa)", color="white", fontsize=11)
    ax2.set_aspect("equal"); ax2.tick_params(colors="#cbd5e1")
    ax2.set_xlabel("Local X (m)", color="#cbd5e1"); ax2.set_ylabel("Local Y (m)", color="#cbd5e1")

    # 3 ảnh mẫu dọc quỹ đạo (đầu, giữa, ngã tư cuối)
    for col, k_i in enumerate([0, 18, 34]):
        axk = fig.add_subplot(gs[1, col])
        im_bytes = base64.b64decode(kf_list[k_i]["front_jpg"])
        axk.imshow(Image.open(BytesIO(im_bytes)))
        axk.set_title(f"Keyframe #{k_i + 1}/39 (t = +{kf_list[k_i]['t_rel_s']}s) — CAM_FRONT", color="white", fontsize=10)
        axk.axis("off")

    fig.suptitle(f"Kiểm chứng Camera-to-LiDAR RGB Fusion & Keyframes — {scene['name']}", color="#38bdf8", fontsize=13.5, fontweight="bold")
    fig.savefig(EVIDENCE_DIR / "08d_basemap_rgb_and_keyframes.png", dpi=140, facecolor="#0b0f17", bbox_inches="tight")
    plt.close(fig)

    print(f"Hoàn tất toàn bộ trong {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
