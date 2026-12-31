"""
Bước 5: Kiểm tra timestamp, độ đồng bộ giữa các cảm biến (keyframes vs sweeps),
thông số intrinsic/extrinsic thực tế và kiểm tra tính trực giao của ma trận xoay R.
"""
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"


def collect_channel_timestamps(nusc: NuScenes, first_sd_token: str):
    ts = []
    tok = first_sd_token
    while tok != "":
        rec = nusc.get("sample_data", tok)
        ts.append((rec["timestamp"], rec["is_key_frame"]))
        tok = rec["next"]
    return ts


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    s0 = nusc.get("sample", scene["first_sample_token"])

    print("=" * 72)
    print(f"1. KIỂM TRA TIMESTAMP & TẦN SỐ THỰC TẾ — {scene['name']}")
    print("=" * 72)
    ref_ts = s0["timestamp"]
    print(f"  Keyframe 0 sample timestamp: {ref_ts} us")
    for ch, tok in sorted(s0["data"].items()):
        series = collect_channel_timestamps(nusc, tok)
        t_vals = np.array([x[0] for x in series], dtype=np.int64)
        n_kf = sum(1 for x in series if x[1])
        dt_ms = np.diff(t_vals) / 1000.0
        freq = 1000.0 / np.median(dt_ms) if len(dt_ms) > 0 else 0.0
        offset_ms = (t_vals[0] - ref_ts) / 1000.0
        print(f"  {ch:<18} | frames={len(t_vals):>3} (kf={n_kf:>2}) | "
              f"median_dt={np.median(dt_ms):>5.1f} ms (~{freq:>4.1f} Hz) | "
              f"offset_vs_sample0={offset_ms:>+6.2f} ms")

    print("\n" + "=" * 72)
    print("2. KIỂM TRA INTRINSIC & EXTRINSIC THỰC TẾ (calibrated_sensor)")
    print("=" * 72)
    for ch in ["LIDAR_TOP", "CAM_FRONT", "CAM_BACK", "RADAR_FRONT"]:
        sd = nusc.get("sample_data", s0["data"][ch])
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        R = Quaternion(cs["rotation"]).rotation_matrix
        det_r = np.linalg.det(R)
        ortho_err = np.max(np.abs(R.T @ R - np.eye(3)))
        print(f"\n  [{ch}]")
        print(f"    translation (ego <- sensor) [m]: {np.round(cs['translation'], 4).tolist()}")
        print(f"    rotation quat [w, x, y, z]     : {np.round(cs['rotation'], 6).tolist()}")
        print(f"    det(R) = {det_r:.8f}, max|R^T R - I| = {ortho_err:.2e}")
        if cs["camera_intrinsic"]:
            K = np.array(cs["camera_intrinsic"])
            print(f"    intrinsic K (3x3):\n{np.round(K, 2)}")
        else:
            print("    intrinsic K: [] (không phải camera)")


if __name__ == "__main__":
    main()
