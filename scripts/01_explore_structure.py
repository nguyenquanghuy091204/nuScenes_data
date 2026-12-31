"""
Bước 3: Khám phá cấu trúc thư mục, dung lượng và 13 bảng JSON của nuScenes v1.0-mini.
Chạy hoàn toàn trên CPU.
"""
import json
import os
from pathlib import Path
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
META_DIR = DATA_DIR / "v1.0-mini"
EVIDENCE_DIR = ROOT / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)


def dir_size_mb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total / (1024 ** 2)


def main():
    print("=" * 70)
    print("1. CẤU TRÚC THƯ MỤC & DUNG LƯỢNG THỰC TẾ")
    print("=" * 70)
    for child in sorted(DATA_DIR.iterdir()):
        if child.is_dir():
            n_files = sum(1 for p in child.rglob("*") if p.is_file())
            print(f"  [DIR ] {child.name:<22} | {n_files:>6} files | {dir_size_mb(child):>8.1f} MB")
        else:
            print(f"  [FILE] {child.name:<22} | {child.stat().st_size / (1024**2):>8.1f} MB")

    print("\nSubfolders trong samples/ và sweeps/:")
    for sub in ["samples", "sweeps"]:
        p = DATA_DIR / sub
        if p.exists():
            items = [f"{c.name} ({sum(1 for x in c.iterdir() if x.is_file())})" for c in sorted(p.iterdir()) if c.is_dir()]
            print(f"  {sub}/: {', '.join(items)}")

    print("\n" + "=" * 70)
    print("2. SỐ LƯỢNG RECORD TRONG TỪNG BẢNG JSON (v1.0-mini)")
    print("=" * 70)
    for jf in sorted(META_DIR.glob("*.json")):
        with open(jf, "r", encoding="utf-8") as f:
            records = json.load(f)
        keys = list(records[0].keys()) if records else []
        print(f"  {jf.name:<26} | {len(records):>6} records | keys={keys}")

    print("\n" + "=" * 70)
    print("3. DANH SÁCH 10 SCENES THỰC TẾ")
    print("=" * 70)
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    for i, sc in enumerate(nusc.scene):
        log = nusc.get("log", sc["log_token"])
        print(f"  [{i}] {sc['name']:<12} | {log['location']:<24} | {sc['nbr_samples']:>2} samples | {sc['description']}")

    print("\n" + "=" * 70)
    print("4. TRUY VẾT KHÓA NGOẠI MẪU (scene -> sample -> sample_data -> pose/calib)")
    print("=" * 70)
    sc0 = nusc.scene[0]
    s0 = nusc.get("sample", sc0["first_sample_token"])
    sd_lidar = nusc.get("sample_data", s0["data"]["LIDAR_TOP"])
    pose = nusc.get("ego_pose", sd_lidar["ego_pose_token"])
    cs = nusc.get("calibrated_sensor", sd_lidar["calibrated_sensor_token"])
    sensor = nusc.get("sensor", cs["sensor_token"])

    print(f"  scene      : {sc0['name']} (token={sc0['token'][:8]}...)")
    print(f"  sample     : ts={s0['timestamp']} us, nbr_anns={len(s0['anns'])}")
    print(f"  sample_data: {sd_lidar['filename']} (is_key_frame={sd_lidar['is_key_frame']})")
    print(f"  sensor     : {sensor['channel']} ({sensor['modality']})")
    print(f"  ego_pose   : t={pose['translation']}, q={pose['rotation']}")
    print(f"  calib      : t={cs['translation']}, q={cs['rotation']}")

    out_txt = EVIDENCE_DIR / "01_structure_summary.txt"
    print(f"\nHoàn tất! Có thể lưu log vào {out_txt.name} khi chạy chuyển hướng.")


if __name__ == "__main__":
    main()
