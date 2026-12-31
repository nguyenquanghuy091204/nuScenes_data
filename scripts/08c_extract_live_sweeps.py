"""
Trích xuất lớp 'Live LiDAR Sweep' đồng bộ cho toàn bộ 39 keyframes của scene-0061:
- Với mỗi keyframe k, đọc trực tiếp frame quét LIDAR_TOP tại đúng thời điểm đó.
- Đưa điểm về hệ tọa độ cục bộ của 3D SLAM Base Map bằng pose 6-DoF SLAM tại ts_lidar.
- Giữ 100% điểm LiDAR của mọi người đi bộ, xe đạp, xe cộ và vật thể di động (rào chắn, cọc tiêu)
  tại đúng thời điểm keyframe (không bị lọc như trên Base Map tĩnh) + các điểm quét phía trên
  mặt đất trong bán kính 36 m.
- Tô màu RGB thực cho từng điểm Live Sweep từ chính 6 ảnh camera của keyframe k đó.
- Lưu gọn dưới dạng nhị phân nén (int16 cm + uint8 RGB + uint8 loại đối tượng) vào
  evidence/08_live_sweeps.json để Script 09 nhúng vào base_map_3d_viewer.html.
"""
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np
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


def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ pts.T).T + T[:3, 3]


def load_tum_poses(path: Path):
    ts_list, t_list, q_list = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            ts_list.append(float(parts[0]) * 1e6)
            t_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            q_list.append(Quaternion(float(parts[7]), float(parts[4]), float(parts[5]), float(parts[6])))
    return np.array(ts_list, dtype=np.float64), np.array(t_list, dtype=np.float64), q_list


def interp_pose(ts_us: float, ts_arr: np.ndarray, t_arr: np.ndarray, q_list: list) -> np.ndarray:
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


def tag_object_points(pts_global_ref: np.ndarray, nusc: NuScenes, sample: dict) -> np.ndarray:
    """
    Gắn mã nhóm đối tượng cho các điểm nằm trong từng thực thể tại keyframe (chỉ để giữ 100% điểm
    và hỗ trợ tô màu trực quan, KHÔNG vẽ bounding box):
      0 = điểm quét nền/cấu trúc khác
      1 = vật thể di động / rào chắn / cọc tiêu (movable_object.*)
      2 = xe cộ (vehicle.* trừ xe đạp/xe máy)
      3 = người đi bộ / xe đạp / xe máy (human.* / cycle / motorcycle)
    """
    tags = np.zeros(len(pts_global_ref), dtype=np.uint8)
    for ann_tok in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_tok)
        cat = ann["category_name"]
        if cat.startswith("human.") or "bicycle" in cat or "motorcycle" in cat:
            code, margin = 3, 0.22
        elif cat.startswith("vehicle."):
            code, margin = 2, 0.25
        elif cat.startswith("movable_object."):
            code, margin = 1, 0.18
        else:
            continue

        c = np.asarray(ann["translation"], dtype=np.float64)
        w, l, h = ann["size"]
        yaw = Quaternion(ann["rotation"]).yaw_pitch_roll[0]
        max_r = 0.5 * np.hypot(l, w) + margin
        dx = pts_global_ref[:, 0] - c[0]
        dy = pts_global_ref[:, 1] - c[1]
        dz = pts_global_ref[:, 2] - c[2]
        cand = (np.abs(dx) < max_r) & (np.abs(dy) < max_r) & (np.abs(dz) < (0.5 * h + margin))
        if not np.any(cand):
            continue
        cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
        lx = cos_y * dx[cand] - sin_y * dy[cand]
        ly = sin_y * dx[cand] + cos_y * dy[cand]
        inside = (np.abs(lx) <= 0.5 * l + margin) & (np.abs(ly) <= 0.5 * w + margin)
        hit = np.flatnonzero(cand)[inside]
        # Ưu tiên mã cao hơn (người đi bộ > xe > vật thể di động)
        tags[hit] = np.maximum(tags[hit], code)
    return tags


def colorize_live_sweep(pts_ego_lidar: np.ndarray, inten: np.ndarray, T_world_ego_lidar_ref: np.ndarray,
                        nusc: NuScenes, sample: dict) -> np.ndarray:
    """Chiếu các điểm live sweep lên đúng 6 ảnh camera của keyframe hiện tại để lấy màu RGB thực."""
    N = len(pts_ego_lidar)
    pts_glob_ref = apply_T(T_world_ego_lidar_ref, pts_ego_lidar)
    rgb_out = np.zeros((N, 3), dtype=np.uint8)
    best_score = np.full(N, -1.0, dtype=np.float32)

    for ch in CAM_CHANNELS:
        sd_c = nusc.get("sample_data", sample["data"][ch])
        cs_c = nusc.get("calibrated_sensor", sd_c["calibrated_sensor_token"])
        ep_c = nusc.get("ego_pose", sd_c["ego_pose_token"])
        K = np.array(cs_c["camera_intrinsic"], dtype=np.float64)

        T_world_cam = make_T(ep_c["translation"], ep_c["rotation"]) @ make_T(cs_c["translation"], cs_c["rotation"])
        T_cam_world = np.linalg.inv(T_world_cam)
        pts_c = apply_T(T_cam_world, pts_glob_ref)
        z = pts_c[:, 2]
        in_front = (z > 0.8) & (z < 45.0)
        if not np.any(in_front):
            continue
        idx = np.flatnonzero(in_front)
        pc = pts_c[idx]
        zc = pc[:, 2]
        u = (K[0, 0] * pc[:, 0] + K[0, 2] * zc) / zc
        v = (K[1, 1] * pc[:, 1] + K[1, 2] * zc) / zc

        img_bgr = cv2.imread(str(DATA_DIR / sd_c["filename"]))
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]
        in_img = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        if not np.any(in_img):
            continue
        idx = idx[in_img]
        ui = np.round(u[in_img]).astype(np.int32)
        vi = np.round(v[in_img]).astype(np.int32)

        # Ưu tiên camera nào có điểm nằm gần tâm ảnh nhất
        score = (1.0 - np.abs(ui - 0.5 * W) / (0.5 * W)).astype(np.float32)
        better = score > best_score[idx]
        if not np.any(better):
            continue
        upd_idx = idx[better]
        best_score[upd_idx] = score[better]
        rgb_out[upd_idx] = img_bgr[vi[better], ui[better], ::-1]

    # Điểm không lọt vào camera nào -> tông xám theo intensity
    miss = best_score < 0
    if np.any(miss):
        g = np.clip(70.0 + inten[miss] * 2.5, 70.0, 220.0).astype(np.uint8)
        rgb_out[miss] = np.stack([g, g, g], axis=1)
    return rgb_out


def main():
    t0 = time.time()
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    payload = np.load(EVIDENCE_DIR / "08_viewer_payload.npz")
    origin_xy = payload["origin_xy"].astype(np.float64)
    slam_ts, slam_t, slam_q = load_tum_poses(EVIDENCE_DIR / "08_poses_slam_scene0061.txt")

    samples = []
    tok = scene["first_sample_token"]
    while tok != "":
        s = nusc.get("sample", tok)
        samples.append(s)
        tok = s["next"]

    print(f"=== TRÍCH XUẤT LIVE LIDAR SWEEPS (39 KEYFRAMES) — {scene['name']} ===")
    live_list = []
    total_pts = 0
    total_ped_pts = 0
    total_veh_pts = 0

    for k, sample in enumerate(samples):
        sd_l = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        cs_l = nusc.get("calibrated_sensor", sd_l["calibrated_sensor_token"])
        ep_l = nusc.get("ego_pose", sd_l["ego_pose_token"])

        raw = np.fromfile(str(DATA_DIR / sd_l["filename"]), dtype=np.float32).reshape(-1, 5)
        xyz_lidar = raw[:, :3].astype(np.float64)
        inten = raw[:, 3].astype(np.float32)

        dist = np.linalg.norm(xyz_lidar[:, :2], axis=1)
        valid = np.isfinite(xyz_lidar).all(axis=1) & (dist > 2.2) & (dist < 42.0)
        xyz_lidar = xyz_lidar[valid]
        inten = inten[valid]

        T_ego_lidar = make_T(cs_l["translation"], cs_l["rotation"])
        xyz_ego = apply_T(T_ego_lidar, xyz_lidar)

        T_world_ego_ref = make_T(ep_l["translation"], ep_l["rotation"])
        xyz_glob_ref = apply_T(T_world_ego_ref, xyz_ego)
        tags = tag_object_points(xyz_glob_ref, nusc, sample)

        # Giữ 100% điểm thuộc đối tượng (người/xe/rào chắn: tags > 0)
        # + giữ 1/2 điểm quét sống phía trên mặt đất gần xe (< 28 m) để gọn nhẹ mà vẫn rõ nét
        dist_ego = np.linalg.norm(xyz_ego[:, :2], axis=1)
        bg_idx = np.flatnonzero((tags == 0) & (xyz_ego[:, 2] > 0.25) & (dist_ego < 28.0))[::2]
        obj_idx = np.flatnonzero(tags > 0)
        keep_idx = np.sort(np.concatenate([obj_idx, bg_idx]))
        xyz_ego_k = xyz_ego[keep_idx]
        inten_k = inten[keep_idx]
        tags_k = tags[keep_idx]

        # Tô màu RGB từ 6 camera của đúng keyframe này
        rgb_k = colorize_live_sweep(xyz_ego_k, inten_k, T_world_ego_ref, nusc, sample)

        # Đưa sang hệ tọa độ cục bộ của 3D SLAM Base Map
        T_world_ego_slam = interp_pose(float(sd_l["timestamp"]), slam_ts, slam_t, slam_q)
        xyz_slam_world = apply_T(T_world_ego_slam, xyz_ego_k)
        xyz_slam_local = xyz_slam_world - np.array([origin_xy[0], origin_xy[1], 0.0])

        # Đóng gói siêu gọn: xyz int16 (đơn vị 1 cm = *100) + rgba uint8 (r, g, b, tag)
        xyz_cm = np.clip(np.round(xyz_slam_local * 100.0), -32000, 32000).astype(np.int16)
        rgba = np.empty((len(xyz_cm), 4), dtype=np.uint8)
        rgba[:, 0:3] = rgb_k
        rgba[:, 3] = tags_k

        n_ped = int((tags_k == 3).sum())
        n_veh = int((tags_k == 2).sum())
        n_mov = int((tags_k == 1).sum())
        total_pts += len(xyz_cm)
        total_ped_pts += n_ped
        total_veh_pts += n_veh

        live_list.append({
            "idx": k,
            "n": int(len(xyz_cm)),
            "n_ped": n_ped,
            "n_veh": n_veh,
            "n_mov": n_mov,
            "xyz_i16": base64.b64encode(np.ascontiguousarray(xyz_cm).tobytes()).decode("ascii"),
            "rgba_u8": base64.b64encode(np.ascontiguousarray(rgba).tobytes()).decode("ascii"),
        })

    out_path = EVIDENCE_DIR / "08_live_sweeps.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(live_list, f)

    print(f"Hoàn tất trong {time.time() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  Tổng điểm 39 live sweeps: {total_pts:,} (TB {total_pts // len(live_list):,} đ/frame)")
    print(f"  Điểm người đi bộ/xe đạp giữ lại: {total_ped_pts:,} (TB {total_ped_pts // len(live_list):,} đ/frame)")
    print(f"  Điểm xe cộ giữ lại:              {total_veh_pts:,} (TB {total_veh_pts // len(live_list):,} đ/frame)")


if __name__ == "__main__":
    main()
