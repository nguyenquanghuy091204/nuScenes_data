"""
Bước 8 & 9: Khám phá bản đồ có sẵn trong v1.0-mini (maps/*.png raster) và
nếu có Map Expansion v1.3 (maps/expansion/*.json) thì phân tích 15 layers,
connectivity và arcline_path_3 để liên hệ sang Lanelet2 / OpenDRIVE.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
EVIDENCE_DIR = ROOT / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    print("=" * 70)
    print("1. CÁC FILE BẢN ĐỒ HIỆN CÓ TRONG data/nuscenes/maps/")
    print("=" * 70)
    maps_dir = DATA_DIR / "maps"
    for p in sorted(maps_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(DATA_DIR)} ({p.stat().st_size / (1024**2):.2f} MB)")

    print("\n" + "=" * 70)
    print("2. THÔNG TIN BẢNG map.json (RASTER MASKS)")
    print("=" * 70)
    for m in nusc.map:
        print(f"  token={m['token'][:8]}... | category={m['category']} | file={m['filename']} | logs={len(m['log_tokens'])}")

    # Render bản đồ raster của scene 0 kèm quỹ đạo ego_pose
    scene = nusc.scene[0]
    log = nusc.get("log", scene["log_token"])
    map_rec = nusc.get("map", log["map_token"])
    mask = map_rec["mask"]
    xs, ys = [], []
    tok = nusc.get("sample", scene["first_sample_token"])["data"]["LIDAR_TOP"]
    while tok != "":
        sd = nusc.get("sample_data", tok)
        t = nusc.get("ego_pose", sd["ego_pose_token"])["translation"]
        xs.append(t[0]); ys.append(t[1])
        tok = sd["next"]

    fig, ax = plt.subplots(figsize=(8, 8))
    # Downsample mask 10x để nhẹ RAM trên máy 8 GB (giữ nguyên hình dạng bản đồ)
    ds = 10
    small_mask = mask.mask()[::ds, ::ds]
    ax.imshow(small_mask, cmap="gray", origin="upper")
    px, py = mask.to_pixel_coords(np.array(xs), np.array(ys))
    px = px / ds
    py = py / ds
    ax.plot(px, py, color="red", lw=2.0, label=f"Quỹ đạo {scene['name']}")
    ax.set_xlim(px.min() - 60, px.max() + 60)
    ax.set_ylim(py.max() + 60, py.min() - 60)
    ax.set_title(f"Bản đồ raster semantic_prior — {log['location']} (resolution={mask.resolution} m/px, hiển thị 1/{ds})")
    ax.legend()
    ax.axis("off")
    out_png = EVIDENCE_DIR / "06a_raster_map_with_trajectory.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")

    # Kiểm tra xem có Map Expansion v1.3 chưa
    exp_dir = maps_dir / "expansion"
    if exp_dir.exists() and list(exp_dir.glob("*.json")):
        print("\n" + "=" * 70)
        print("3. ĐÃ PHÁT HIỆN MAP EXPANSION v1.3 — THỐNG KÊ LAYERS")
        print("=" * 70)
        for jf in sorted(exp_dir.glob("*.json")):
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"\n  [{jf.name}] (version={data.get('version')})")
            for k, v in data.items():
                if isinstance(v, (list, dict)):
                    print(f"    - {k:<18}: {len(v):>6} records")
    else:
        print("\n[CHÚ Ý] Chưa có thư mục maps/expansion/*.json (Map Expansion v1.3).")
        print("        Bạn có thể tải nuScenes-map-expansion-v1.3.zip (398.5 MB) từ nuscenes.org/download")
        print("        rồi giải nén vào data/nuscenes/maps/ để chạy tiếp phân tích 15 layers vector!")


if __name__ == "__main__":
    main()
