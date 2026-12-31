"""
Trình xem 3D HTML cục bộ (evidence/base_map_3d_viewer.html & ~/hdmap_viewer/base_map_3d_viewer.html)
— Phiên bản giao diện tối giản, thoáng, dễ nhìn (~85% diện tích cho bản đồ 3D):
- Bảng điều khiển trái nhỏ gọn (262 px), chia 3 tab (Hiển thị / Bộ lọc / Công cụ), có nút thu gọn toàn bộ.
- Bảng chỉ số góc trên-phải mặc định thu gọn thành 1 thẻ nhỏ 1 dòng (ATE • Drift • FPS), bấm mới bung chi tiết.
- Khung ảnh Camera gốc mở sẵn ở góc dưới-phải, có nút thu gọn thành thanh gọn 1 dòng.
- Tinh chỉnh bảng màu 'HD High-Contrast' dịu mắt, hài hòa, giữ vạch sơn trắng/vàng siêu nét trên nền tối sâu.
- Giữ trọn vẹn 640,000 điểm 3D SLAM (382/382 sweeps), chế độ RGB 6 Camera, Live LiDAR Sweep (không box),
  39 keyframes (CAM_FRONT + 6 Cam 360°), 100% offline không CDN.
"""
import base64
import json
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "evidence"
BRAVE_DIR = Path.home() / "hdmap_viewer"


def pack_compact_cloud_b64(xyz: np.ndarray, inten: np.ndarray, gnd: np.ndarray, rgb: np.ndarray,
                           traj_xy: np.ndarray, max_ground: int = 300_000, max_struct: int = 340_000,
                           near_gnd_m: float = 18.0, near_struct_m: float = 28.0):
    rng = np.random.default_rng(42)
    tree = cKDTree(traj_xy)
    dists, _ = tree.query(xyz[:, :2], k=1)

    g_all = np.flatnonzero(gnd == 1)
    if len(g_all) <= max_ground:
        g_idx = g_all
    else:
        g_near = g_all[dists[g_all] <= near_gnd_m]
        g_far = g_all[dists[g_all] > near_gnd_m]
        g_paint = g_near[inten[g_near] >= 28.0]
        g_asphalt = g_near[inten[g_near] < 28.0]

        chosen = []
        if len(g_paint) >= max_ground:
            chosen.append(rng.choice(g_paint, size=max_ground, replace=False))
        else:
            chosen.append(g_paint)
            rem = max_ground - len(g_paint)
            near_quota = min(len(g_asphalt), int(rem * 0.85))
            if near_quota > 0:
                chosen.append(rng.choice(g_asphalt, size=near_quota, replace=False))
            rem2 = rem - near_quota
            if rem2 > 0 and len(g_far) > 0:
                chosen.append(rng.choice(g_far, size=min(rem2, len(g_far)), replace=False))
        g_idx = np.sort(np.concatenate(chosen))

    s_all = np.flatnonzero(gnd == 0)
    if len(s_all) <= max_struct:
        s_idx = s_all
    else:
        s_near = s_all[dists[s_all] <= near_struct_m]
        s_far = s_all[dists[s_all] > near_struct_m]
        if len(s_near) >= max_struct:
            s_idx = np.sort(rng.choice(s_near, size=max_struct, replace=False))
        else:
            rem = max_struct - len(s_near)
            s_take_far = rng.choice(s_far, size=min(rem, len(s_far)), replace=False) if len(s_far) > 0 else np.array([], dtype=np.int64)
            s_idx = np.sort(np.concatenate([s_near, s_take_far]))

    idx = np.concatenate([g_idx, s_idx])

    xyz_i16 = np.clip(np.round(xyz[idx] * 200.0), -32700, 32700).astype(np.int16)
    attr_u8 = np.empty((len(idx), 5), dtype=np.uint8)
    attr_u8[:, 0:3] = rgb[idx]
    attr_u8[:, 3] = np.clip(np.round(inten[idx]), 0, 255).astype(np.uint8)
    attr_u8[:, 4] = gnd[idx].astype(np.uint8) * 255

    return (
        base64.b64encode(np.ascontiguousarray(xyz_i16).tobytes()).decode("ascii"),
        base64.b64encode(np.ascontiguousarray(attr_u8).tobytes()).decode("ascii"),
        len(idx),
        len(g_idx),
        len(s_idx),
    )


def main():
    payload = np.load(EVIDENCE_DIR / "08_viewer_payload.npz")
    with open(EVIDENCE_DIR / "08_slam_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(EVIDENCE_DIR / "08_keyframes_media.json", "r", encoding="utf-8") as f:
        keyframes = json.load(f)
    with open(EVIDENCE_DIR / "08_live_sweeps.json", "r", encoding="utf-8") as f:
        live_sweeps = json.load(f)
    with open(EVIDENCE_DIR / "08_basemap_crop_scene0061.png", "rb") as f:
        basemap_b64 = base64.b64encode(f.read()).decode("ascii")

    traj_slam_arr = payload["traj_slam"]
    traj_ref_arr = payload["traj_ref"]

    slam_xyz_b64, slam_attr_b64, slam_n, slam_gn, slam_sn = pack_compact_cloud_b64(
        payload["slam_xyz"], payload["slam_int"], payload["slam_gnd"], payload["slam_rgb"],
        traj_slam_arr[:, :2], max_ground=300_000, max_struct=340_000
    )
    ref_xyz_b64, ref_attr_b64, ref_n, _, _ = pack_compact_cloud_b64(
        payload["ref_xyz"], payload["ref_int"], payload["ref_gnd"], payload["ref_rgb"],
        traj_ref_arr[:, :2], max_ground=60_000, max_struct=40_000
    )

    traj_slam = np.round(traj_slam_arr, 3).tolist()
    traj_ref = np.round(traj_ref_arr, 3).tolist()
    extent_local = [round(float(v), 3) for v in payload["extent_local"]]
    cx = 0.5 * (extent_local[0] + extent_local[1])
    cy = 0.5 * (extent_local[2] + extent_local[3])

    data_blob = {
        "metrics": metrics,
        "slam_n": slam_n,
        "slam_gn": slam_gn,
        "slam_sn": slam_sn,
        "ref_n": ref_n,
        "extent": extent_local,
        "center": [round(cx, 2), round(cy, 2)],
        "traj_slam": traj_slam,
        "traj_ref": traj_ref,
    }

    p = metrics["params"]
    rgb_cov = metrics.get("slam_rgb_coverage_pct", 93.6)
    ab_rows_html = "".join(
        f"<tr><td>{x['voxel_m']:.2f} m</td><td>{x['ground_points']:,}</td><td>{x['high_intensity_pts_ge35']:,}</td><td>{x['ratio_vs_005']*100:.1f}%</td></tr>"
        for x in metrics["voxel_ablation_ground"]
    )

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>3D SLAM Base Map — {metrics['scene']} ({metrics['map_name']})</title>
<style>
  :root {{
    --bg: #05070b;
    --panel: rgba(14, 19, 28, 0.84);
    --panel-solid: #0f1520;
    --surface: rgba(255, 255, 255, 0.05);
    --surface-hover: rgba(255, 255, 255, 0.10);
    --border: rgba(255, 255, 255, 0.10);
    --text: #eef2f7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.16);
    --warn-bg: rgba(250, 204, 21, 0.08);
    --warn-bd: rgba(250, 204, 21, 0.28);
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text); }}
  #glcanvas {{ width: 100vw; height: 100vh; display: block; cursor: grab; }}
  #glcanvas:active {{ cursor: grabbing; }}
  #glcanvas.measure-mode {{ cursor: crosshair; }}

  .glass {{
    position: fixed;
    background: var(--panel);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.50);
    z-index: 10;
  }}

  /* Nút mở lại bảng trái khi đang thu gọn */
  #btnExpandLeft {{
    top: 14px; left: 14px; display: none;
    padding: 8px 13px; border-radius: 999px; font-size: 12.2px; font-weight: 600;
    align-items: center; gap: 7px; cursor: pointer; color: var(--text);
  }}
  #btnExpandLeft:hover {{ border-color: var(--accent); background: rgba(20, 30, 44, 0.92); }}

  /* Bảng điều khiển trái siêu gọn (262 px, chia 3 tab) */
  #sidebar {{
    top: 14px; left: 14px; width: 264px; max-height: calc(100vh - 28px);
    display: flex; flex-direction: column; overflow: hidden;
  }}
  .sb-head {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 14px 10px; border-bottom: 1px solid var(--border);
  }}
  .sb-title {{ font-size: 13.8px; font-weight: 700; letter-spacing: -0.01em; }}
  .sb-sub {{ font-size: 10.8px; color: var(--muted); margin-top: 1px; }}

  /* Thanh 3 Tab */
  .tabs {{
    display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 4px;
    padding: 8px 10px; border-bottom: 1px solid var(--border);
    background: rgba(0, 0, 0, 0.16);
  }}
  .tab-btn {{
    padding: 6px 4px; border-radius: 8px; border: 1px solid transparent;
    background: transparent; color: var(--muted); font-size: 11.5px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }}
  .tab-btn:hover {{ color: var(--text); background: var(--surface); }}
  .tab-btn.active {{
    color: #f8fafc; background: var(--accent-soft);
    border-color: rgba(56, 189, 248, 0.35);
  }}

  .sb-body {{ padding: 12px 14px 14px; overflow-y: auto; }}
  .sb-body::-webkit-scrollbar {{ width: 4px; }}
  .sb-body::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,0.18); border-radius: 4px; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}

  .group {{ margin-bottom: 13px; }}
  .group:last-child {{ margin-bottom: 0; }}
  .g-label {{
    font-size: 10.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); margin-bottom: 7px;
  }}

  select {{
    width: 100%; padding: 7px 9px; border-radius: 9px; border: 1px solid var(--border);
    background: rgba(10, 15, 24, 0.9); color: var(--text); font-size: 12px; cursor: pointer;
    outline: none;
  }}
  select:focus {{ border-color: var(--accent); }}

  .legend-bar {{
    height: 6px; border-radius: 99px; margin-top: 7px;
    background: linear-gradient(90deg, #1b2029 0%, #f1f5f9 28%, #a855f7 52%, #22c55e 75%, #3b82f6 100%);
  }}
  .legend-labels {{ display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-top: 3px; }}

  /* Switch / Toggle gọn gàng */
  .tog-row {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 0; font-size: 12px; cursor: pointer; user-select: none;
  }}
  .tog-left {{ display: flex; align-items: center; gap: 8px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }}
  .tog-row input[type="checkbox"] {{
    appearance: none; -webkit-appearance: none; width: 32px; height: 18px;
    background: rgba(255,255,255,0.14); border-radius: 999px; position: relative;
    cursor: pointer; transition: background 0.16s; flex-shrink: 0;
  }}
  .tog-row input[type="checkbox"]::after {{
    content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px;
    border-radius: 50%; background: #cbd5e1; transition: transform 0.16s, background 0.16s;
  }}
  .tog-row input[type="checkbox"]:checked {{ background: rgba(56, 189, 248, 0.55); }}
  .tog-row input[type="checkbox"]:checked::after {{ transform: translateX(14px); background: #ffffff; }}

  .sub-box {{
    margin: 4px 0 6px; padding: 8px 9px; border-radius: 9px;
    background: var(--surface); border: 1px solid rgba(255,255,255,0.06);
  }}
  .live-chips {{ display: flex; gap: 8px; flex-wrap: wrap; font-size: 10.4px; color: var(--muted); margin-top: 6px; }}
  .live-chips span {{ display: inline-flex; align-items: center; gap: 4px; }}

  /* Sliders */
  .ctrl-row {{ margin-bottom: 11px; }}
  .ctrl-label {{ display: flex; justify-content: space-between; font-size: 11.8px; margin-bottom: 4px; }}
  .ctrl-val {{ color: var(--accent); font-weight: 600; font-variant-numeric: tabular-nums; }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); cursor: pointer; height: 4px; }}

  /* Buttons */
  .btn-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button {{
    padding: 7px 9px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--surface); color: var(--text); font-size: 11.7px; font-weight: 500;
    cursor: pointer; transition: all 0.15s;
  }}
  button:hover {{ background: var(--surface-hover); border-color: rgba(56, 189, 248, 0.45); }}
  button.active {{
    background: var(--accent-soft); border-color: rgba(56, 189, 248, 0.65);
    color: #e0f2fe; font-weight: 600;
  }}
  button.icon-btn {{
    padding: 4px 8px; border-radius: 8px; font-size: 11.5px; line-height: 1.2;
  }}
  button.full {{ width: 100%; margin-bottom: 7px; text-align: left; padding: 8px 11px; }}

  #measure-box {{
    margin: 4px 0 10px; padding: 8px 10px; border-radius: 9px;
    background: var(--warn-bg); border: 1px solid var(--warn-bd);
    font-size: 11.4px; color: #fde68a; display: none; line-height: 1.45;
  }}
  .hints {{
    font-size: 11px; color: var(--muted); line-height: 1.65;
    padding: 9px 10px; border-radius: 9px; background: var(--surface);
  }}
  .hints b {{ color: var(--text); font-weight: 600; }}

  /* Góc trên-phải: Thẻ chỉ số mặc định thu gọn 1 dòng */
  #hud-wrap {{
    top: 14px; right: 14px; display: flex; flex-direction: column; align-items: flex-end; gap: 8px;
    background: transparent; border: none; box-shadow: none; backdrop-filter: none;
  }}
  #hud-pill {{
    padding: 7px 13px; border-radius: 999px; cursor: pointer;
    display: flex; align-items: center; gap: 10px; font-size: 11.8px;
    background: var(--panel); backdrop-filter: blur(14px);
    border: 1px solid var(--border); box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    color: var(--text); transition: border-color 0.15s;
  }}
  #hud-pill:hover {{ border-color: var(--accent); }}
  .pill-sep {{ color: rgba(255,255,255,0.22); }}
  .pill-fps {{ color: #4ade80; font-weight: 700; font-variant-numeric: tabular-nums; }}

  #hud-card {{
    width: 304px; padding: 12px 14px; display: none;
    background: var(--panel); backdrop-filter: blur(14px);
    border: 1px solid var(--border); border-radius: 14px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.55);
  }}
  .metric-grid {{ display: grid; grid-template-columns: 1fr auto; gap: 5px 10px; font-size: 11.5px; }}
  .m-key {{ color: var(--muted); }}
  .m-val {{ color: #f8fafc; font-weight: 600; font-variant-numeric: tabular-nums; text-align: right; }}
  .note-box {{
    margin-top: 9px; padding: 7px 9px; border-radius: 8px; font-size: 10.6px; line-height: 1.4;
    background: var(--warn-bg); border: 1px solid var(--warn-bd); color: #fde68a;
  }}

  /* Góc dưới-phải: Khung ảnh Camera gốc mở sẵn, có nút thu gọn */
  #cam-panel {{
    bottom: 14px; right: 14px; width: 356px; padding: 10px 12px;
    transition: width 0.2s ease;
  }}
  #cam-panel.wide {{ width: 492px; }}
  #cam-panel.collapsed {{ width: 296px; padding: 8px 11px; }}
  .cam-head {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .cam-title {{ font-size: 12px; font-weight: 700; display: flex; align-items: center; gap: 6px; }}
  .cam-tabs {{ display: flex; gap: 4px; align-items: center; }}
  #camBody {{ margin-top: 8px; }}
  #camImgWrap {{
    position: relative; width: 100%; border-radius: 10px; overflow: hidden;
    border: 1px solid var(--border); background: #000;
  }}
  #camImg {{ width: 100%; display: block; object-fit: cover; }}
  #camBadge {{
    position: absolute; left: 8px; bottom: 7px; padding: 3px 8px; border-radius: 6px;
    background: rgba(8, 12, 20, 0.78); backdrop-filter: blur(6px);
    color: #f8fafc; font-size: 10.8px; font-variant-numeric: tabular-nums;
  }}
  .cam-ctrl {{ display: flex; align-items: center; gap: 5px; margin-top: 8px; }}
  .cam-ctrl input[type="range"] {{ flex: 1; }}
  .cam-meta {{
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 6px; font-size: 11px; color: var(--muted);
  }}
  #camMiniBar {{
    display: none; align-items: center; gap: 6px; margin-top: 7px;
  }}
  #camMiniBar input[type="range"] {{ flex: 1; }}

  /* Modal Reproducibility & Ablation */
  #modalOverlay {{
    position: fixed; inset: 0; background: rgba(4, 8, 16, 0.72); backdrop-filter: blur(6px);
    display: none; align-items: center; justify-content: center; z-index: 50;
  }}
  #modalCard {{
    width: 620px; max-width: 92vw; max-height: 85vh; overflow-y: auto;
    background: var(--panel-solid); border: 1px solid var(--border); border-radius: 16px;
    padding: 20px 22px; box-shadow: 0 24px 60px rgba(0,0,0,0.7);
  }}
  #modalCard h3 {{ font-size: 14.5px; margin-bottom: 10px; color: var(--accent); }}
  #modalCard table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-bottom: 14px; }}
  #modalCard th, #modalCard td {{ padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }}
  #modalCard th {{ color: var(--muted); font-weight: 600; }}
</style>
</head>
<body>
<canvas id="glcanvas"></canvas>

<!-- Nút hiện lại bảng trái khi đã thu gọn -->
<button id="btnExpandLeft" class="glass">☰ Điều khiển</button>

<!-- Bảng điều khiển trái siêu gọn (3 tab) -->
<div id="sidebar" class="glass">
  <div class="sb-head">
    <div>
      <div class="sb-title">3D SLAM Base Map</div>
      <div class="sb-sub">{metrics['scene']} • 640k điểm • 382 sweeps</div>
    </div>
    <button id="btnCollapseLeft" class="icon-btn" title="Thu gọn bảng điều khiển">◀</button>
  </div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tabView">Hiển thị</button>
    <button class="tab-btn" data-tab="tabFilter">Bộ lọc</button>
    <button class="tab-btn" data-tab="tabTools">Công cụ</button>
  </div>

  <div class="sb-body">
    <!-- TAB 1: HIỂN THỊ -->
    <div id="tabView" class="tab-pane active">
      <div class="group">
        <div class="g-label">Chế độ màu Base Map</div>
        <select id="colorMode">
          <option value="5" selected>✨ HD High-Contrast (Dịu mắt)</option>
          <option value="4">🎨 Màu thực RGB (6 Camera — {rgb_cov}%)</option>
          <option value="1">Intensity (Soi vạch sơn 0.05m)</option>
          <option value="0">Độ cao Z (Viridis)</option>
          <option value="2">Mặt đường vs Cấu trúc</option>
          <option value="3">So sánh SLAM vs Ref</option>
        </select>
        <div id="legendBar" class="legend-bar"></div>
        <div id="legendLabels" class="legend-labels"><span>Đường/Vạch</span><span>Bó vỉa</span><span>Cây</span><span>Nhà 3D</span></div>
      </div>

      <div class="group">
        <div class="g-label">Lớp dữ liệu chính</div>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#e2e8f0"></span>Base Map tĩnh (640k)</span>
          <input type="checkbox" id="chkSlam" checked />
        </label>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#34d399"></span>Live LiDAR (Người & Xe)</span>
          <input type="checkbox" id="chkLive" checked />
        </label>
        <div id="liveSubBox" class="sub-box">
          <select id="liveMode">
            <option value="0" selected>Màu phân loại (Người / Xe / Rào)</option>
            <option value="1">Màu thực RGB (chỉ Người & Xe)</option>
            <option value="2">Toàn bộ khung Live Sweep (RGB)</option>
          </select>
          <div class="live-chips">
            <span><i class="dot" style="background:#34d399"></i>Người</span>
            <span><i class="dot" style="background:#fb7185"></i>Xe cộ</span>
            <span><i class="dot" style="background:#fbbf24"></i>Rào chắn</span>
          </div>
        </div>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#fb923c"></span>Quỹ đạo 3D SLAM</span>
          <input type="checkbox" id="chkTrajSlam" checked />
        </label>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#facc15"></span>Nón góc nhìn Camera</span>
          <input type="checkbox" id="chkCamFrustum" checked />
        </label>
      </div>

      <div class="group">
        <div class="g-label">Góc nhìn nhanh</div>
        <div class="btn-grid">
          <button id="btnViewHD" class="active">✨ HD Nét</button>
          <button id="btnViewRGB">🎨 3D RGB</button>
          <button id="btnViewBEV">🛰️ Từ trên (BEV)</button>
          <button id="btnViewDriver">🚗 Góc nhìn xe</button>
        </div>
      </div>
    </div>

    <!-- TAB 2: BỘ LỌC & LỚP PHỤ -->
    <div id="tabFilter" class="tab-pane">
      <div class="group">
        <div class="g-label">Kích thước & Lọc không gian</div>
        <div class="ctrl-row">
          <div class="ctrl-label"><span>Cỡ điểm Base Map</span><span class="ctrl-val" id="valPtSize">1.5 px</span></div>
          <input type="range" id="sldPtSize" min="1.0" max="4.5" step="0.1" value="1.5" />
        </div>
        <div class="ctrl-row">
          <div class="ctrl-label"><span>Cỡ điểm Live (Người/Xe)</span><span class="ctrl-val" id="valLiveSize">3.8 px</span></div>
          <input type="range" id="sldLiveSize" min="1.5" max="7.0" step="0.2" value="3.8" />
        </div>
        <div class="ctrl-row">
          <div class="ctrl-label"><span>Cắt trần Z max</span><span class="ctrl-val" id="valZMax">18.0 m</span></div>
          <input type="range" id="sldZMax" min="-0.2" max="18.0" step="0.1" value="18.0" />
        </div>
        <div class="ctrl-row">
          <div class="ctrl-label"><span>Cắt đáy Z min</span><span class="ctrl-val" id="valZMin">-2.0 m</span></div>
          <input type="range" id="sldZMin" min="-2.5" max="4.0" step="0.1" value="-2.0" />
        </div>
        <div class="ctrl-row">
          <div class="ctrl-label"><span>Intensity tối thiểu</span><span class="ctrl-val" id="valIMin">0</span></div>
          <input type="range" id="sldIMin" min="0" max="120" step="1" value="0" />
        </div>
      </div>

      <div class="group">
        <div class="g-label">Lớp tham chiếu phụ</div>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#38bdf8"></span>Base Map Ref (ego_pose)</span>
          <input type="checkbox" id="chkRef" />
        </label>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#22d3ee"></span>Quỹ đạo 2D (ego_pose)</span>
          <input type="checkbox" id="chkTrajRef" />
        </label>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#cbd5e1"></span>Ảnh nền Basemap PNG</span>
          <input type="checkbox" id="chkBasemap" />
        </label>
        <div class="ctrl-row" style="margin-top:4px;">
          <div class="ctrl-label"><span>Độ mờ Basemap PNG</span><span class="ctrl-val" id="valBgAlpha">35%</span></div>
          <input type="range" id="sldBgAlpha" min="0" max="100" step="5" value="35" />
        </div>
        <label class="tog-row">
          <span class="tog-left"><span class="dot" style="background:#64748b"></span>Lưới tọa độ 10 m</span>
          <input type="checkbox" id="chkGrid" />
        </label>
      </div>
    </div>

    <!-- TAB 3: CÔNG CỤ -->
    <div id="tabTools" class="tab-pane">
      <div class="group">
        <div class="g-label">Tiện ích kiểm tra</div>
        <button id="btnMeasure" class="full">📏 Đo khoảng cách 2 điểm trên đường</button>
        <div id="measure-box">
          Click 2 điểm trên mặt đường (Z = 0).<br/>
          <span id="measureText">Chưa chọn điểm nào.</span>
        </div>
        <button id="btnSnap" class="full">📸 Chụp màn hình 3D (.png)</button>
        <button id="btnRepro" class="full">📋 Bảng Thông số Tái lập & Ablation</button>
      </div>

      <div class="group">
        <div class="g-label">Điều khiển nhanh</div>
        <div class="hints">
          <b>Chuột trái + kéo:</b> Xoay góc nhìn 3D<br/>
          <b>Chuột phải / Shift + kéo:</b> Di chuyển ngang<br/>
          <b>Cuộn chuột:</b> Phóng to / Thu nhỏ<br/>
          <b>Phím ← / →:</b> Chuyển Keyframe trước / sau
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Góc trên-phải: Thẻ chỉ số 1 dòng (mặc định thu gọn, bấm để mở chi tiết) -->
<div id="hud-wrap" class="glass">
  <div id="hud-pill" title="Bấm để xem chi tiết chỉ số đánh giá SLAM">
    <span>📊 ATE <b>{metrics['ate_rmse_2d_m']:.3f}m</b></span>
    <span class="pill-sep">|</span>
    <span>Drift <b>{metrics['drift_pct_of_dist']:.2f}%</b></span>
    <span class="pill-sep">|</span>
    <span id="fpsLabel" class="pill-fps">-- FPS</span>
    <span id="hudArrow" style="color:var(--muted); margin-left:2px;">▾</span>
  </div>
  <div id="hud-card">
    <div class="metric-grid">
      <span class="m-key">Tốc độ KISS-ICP (CPU)</span><span class="m-val">{metrics['slam_fps_cpu']} FPS ({metrics['slam_runtime_s']}s)</span>
      <span class="m-key">Điểm PLY / Hiển thị</span><span class="m-val">{metrics['slam_map_points']:,} / {slam_n:,}</span>
      <span class="m-key">ATE 2D (neo / Umeyama)</span><span class="m-val">{metrics['ate_rmse_2d_m']:.3f} / {metrics['ate_umeyama_2d_m']:.3f} m</span>
      <span class="m-key">End-point Drift 2D</span><span class="m-val">{metrics['end_point_drift_2d_m']:.3f} m ({metrics['drift_pct_of_dist']:.2f}%)</span>
      <span class="m-key">Yaw RMSE / Max</span><span class="m-val">{metrics['yaw_rmse_deg']:.3f}° / {metrics['yaw_max_deg']:.2f}°</span>
      <span class="m-key">RPE 50ms / 1.0s</span><span class="m-val">{metrics['rpe_1frame_trans_m']:.4f} / {metrics['rpe_1sec_trans_m']:.4f} m</span>
      <span class="m-key">Chamfer (SLAM vs Ref)</span><span class="m-val">{metrics['chamfer_mean_m']:.3f} m (P95: {metrics['chamfer_p95_m']:.2f}m)</span>
      <span class="m-key">Phủ RGB 6-Cam / Phẳng Z</span><span class="m-val">{rgb_cov}% / std {metrics['slam_ground_std_z_m']:.3f}m</span>
    </div>
    <div class="note-box">
      <code>ego_pose</code> có <b>z = 0</b> (localization 2D), chỉ dùng đối chiếu XY + Yaw, không phải GT 6-DoF 3D độc lập.
    </div>
  </div>
</div>

<!-- Góc dưới-phải: Khung ảnh Camera gốc mở sẵn, có nút thu gọn -->
<div id="cam-panel" class="glass">
  <div class="cam-head">
    <div class="cam-title">📷 Camera gốc <span id="camKfMini" style="font-weight:500; color:var(--muted); font-size:11px;">(1/39)</span></div>
    <div class="cam-tabs">
      <button id="btnCamFront" class="icon-btn active">FRONT</button>
      <button id="btnCamGrid6" class="icon-btn">6 Cam</button>
      <button id="btnToggleCam" class="icon-btn" title="Thu gọn / Mở rộng khung ảnh">−</button>
    </div>
  </div>

  <!-- Thanh siêu gọn khi thu gọn khung ảnh -->
  <div id="camMiniBar">
    <button id="btnKfPlayMini" class="icon-btn">▶</button>
    <input type="range" id="sldKfMini" min="0" max="{len(keyframes)-1}" step="1" value="0" />
  </div>

  <div id="camBody">
    <div id="camImgWrap">
      <img id="camImg" alt="nuScenes original camera" />
      <div id="camBadge">KF 1/39 • +0.00s</div>
    </div>
    <div class="cam-ctrl">
      <button id="btnKfPrev" class="icon-btn" title="Trước (←)">◀</button>
      <button id="btnKfPlay" class="icon-btn" title="Chạy tự động">▶ Chạy</button>
      <button id="btnKfNext" class="icon-btn" title="Sau (→)">▶</button>
      <input type="range" id="sldKf" min="0" max="{len(keyframes)-1}" step="1" value="0" />
    </div>
    <div class="cam-meta">
      <span id="kfPosText">Người 0 • Xe 0 • Rào 0</span>
      <button id="btnFollowCam" class="icon-btn">👁️ Theo xe</button>
    </div>
  </div>
</div>

<!-- Modal Thông số tái lập & Ablation -->
<div id="modalOverlay">
  <div id="modalCard">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
      <h3 style="margin:0;">Thông số Tái lập (Reproducibility) & Ablation Voxel</h3>
      <button id="btnCloseModal" class="icon-btn">Đóng ✕</button>
    </div>
    <table>
      <tr><th>Tham số</th><th>Giá trị</th></tr>
      <tr><td>Thuật toán & Phiên bản</td><td>KISS-ICP v{metrics['kiss_icp_version']} (CPU-only, không dùng ego_pose khi ước lượng)</td></tr>
      <tr><td>Dữ liệu đầu vào</td><td>nuScenes v1.0-mini — {metrics['scene']} ({metrics['map_name']}), ghép đủ <b>{metrics['sweeps_merged_for_map']}/382 sweeps</b> LIDAR_TOP (20 Hz)</td></tr>
      <tr><td>Lọc bán kính & Deskew</td><td>min={p['min_range_m']}m, max={p['max_range_m']}m, deskew={p['deskew']} ({p['deskew_reason']})</td></tr>
      <tr><td>Dual-Res Map Voxel</td><td>Ground = <b>{p['map_ground_voxel_m']} m</b> ({metrics['slam_ground_points']:,} đ PLY / {slam_gn:,} đ WebGL) | Structure = <b>{p['map_struct_voxel_m']} m</b> ({metrics['slam_struct_points']:,} đ PLY / {slam_sn:,} đ WebGL)</td></tr>
      <tr><td>Vật thể động & Live Sweep</td><td>Base Map tĩnh lọc {metrics['dynamic_instances_filtered']}/{metrics['total_instances']} vật thể ({metrics['dynamic_points_removed']:,} đ); Live Sweep giữ 100% điểm người/xe theo từng KF</td></tr>
      <tr><td>Tô màu RGB 6 Camera</td><td>Chiếu 3D → 6 camera qua 39 keyframes ({metrics.get('rgb_cameras_used', 234)} ảnh), Z-buffer 4×4 px + che bbox động → phủ <b>{rgb_cov}%</b></td></tr>
    </table>
    <h3>Thí nghiệm Ablation độ phân giải Voxel lớp mặt đường</h3>
    <table>
      <tr><th>Voxel Size</th><th>Điểm mặt đường</th><th>Điểm vạch sơn (intensity ≥ 35)</th><th>Tỷ lệ giữ điểm</th></tr>
      {ab_rows_html}
    </table>
    <div style="font-size:11.5px; color:var(--muted); line-height:1.45;">
      Bằng chứng kèm theo trong <code>evidence/</code>: <code>08_base_map_slam_rgb_scene0061.ply</code> (2.56 triệu điểm), <code>08d_basemap_rgb_and_keyframes.png</code>, <code>08b_dynamic_filter_before_after.png</code>, <code>08c_voxel_ablation.png</code>.
    </div>
  </div>
</div>

<script>
const META = {json.dumps(data_blob, ensure_ascii=False)};
const KEYFRAMES = {json.dumps(keyframes, ensure_ascii=False)};
const LIVE_SWEEPS = {json.dumps(live_sweeps, ensure_ascii=False)};
const SLAM_XYZ_B64  = "{slam_xyz_b64}";
const SLAM_ATTR_B64 = "{slam_attr_b64}";
const REF_XYZ_B64   = "{ref_xyz_b64}";
const REF_ATTR_B64  = "{ref_attr_b64}";
const BASEMAP_SRC = "data:image/png;base64,{basemap_b64}";

function decodeUint8(b64) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}}
function decodeInt16Meters(b64, scale) {{
  const i16 = new Int16Array(decodeUint8(b64).buffer);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] * scale;
  return f32;
}}

const M4 = {{
  perspective(fovy, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,(2*far*near)*nf,0]);
  }},
  lookAt(eye, target, up) {{
    let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
    let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
    let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
    let xl = Math.hypot(xx, xy, xz);
    if (xl < 1e-6) {{ xx=1; xy=0; xz=0; }} else {{ xx/=xl; xy/=xl; xz/=xl; }}
    let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
    return new Float32Array([
      xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
    ]);
  }},
  mul(a, b) {{
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
    return o;
  }},
  invert(m) {{
    const inv = new Float32Array(16);
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (Math.abs(det) < 1e-12) return null;
    det = 1.0 / det;
    for (let i = 0; i < 16; i++) inv[i] *= det;
    return inv;
  }}
}};

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl", {{ antialias: true, preserveDrawingBuffer: true }});
function compile(type, src) {{
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
function makeProg(vs, fs) {{
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}}

const ptProg = makeProg(`
  attribute vec3 aPos;
  attribute vec3 aRgb;
  attribute float aIntN;
  attribute float aGndN;
  uniform mat4 uMVP; uniform float uPtSize, uZMin, uZMax, uIMin;
  uniform int uColorMode; uniform vec3 uFixedColor;
  varying vec3 vColor; varying float vVisible;
  vec3 viridis(float t) {{
    t = clamp(t, 0.0, 1.0);
    vec3 c0=vec3(0.267,0.005,0.329), c1=vec3(0.230,0.322,0.546), c2=vec3(0.128,0.567,0.551), c3=vec3(0.369,0.789,0.383), c4=vec3(0.993,0.906,0.144);
    if (t<0.25) return mix(c0,c1,t*4.0); if (t<0.50) return mix(c1,c2,(t-0.25)*4.0);
    if (t<0.75) return mix(c2,c3,(t-0.50)*4.0); return mix(c3,c4,(t-0.75)*4.0);
  }}
  vec3 inferno(float t) {{
    t = clamp(t, 0.0, 1.0);
    vec3 c0=vec3(0.08,0.04,0.18), c1=vec3(0.45,0.10,0.43), c2=vec3(0.84,0.29,0.25), c3=vec3(0.99,0.65,0.15), c4=vec3(0.99,0.98,0.65);
    if (t<0.25) return mix(c0,c1,t*4.0); if (t<0.50) return mix(c1,c2,(t-0.25)*4.0);
    if (t<0.75) return mix(c2,c3,(t-0.50)*4.0); return mix(c3,c4,(t-0.75)*4.0);
  }}
  void main() {{
    float inten = aIntN * 255.0;
    if (aPos.z < uZMin || aPos.z > uZMax || inten < uIMin) {{
      vVisible = 0.0; gl_Position = vec4(2.0,2.0,2.0,1.0); gl_PointSize = 0.0; return;
    }}
    vVisible = 1.0; gl_Position = uMVP * vec4(aPos, 1.0); gl_PointSize = uPtSize;

    if (uColorMode == 5) {{
      // ✨ HD HIGH-CONTRAST DỊU MẮT: vạch sơn trắng/vàng siêu sắc, tông cây/bó vỉa/nhà cân bằng, không chói gắt
      float shade = 0.48 + 0.52 * clamp(inten / 42.0, 0.0, 1.0);
      if (aGndN > 0.5) {{
        float paint = smoothstep(24.0, 50.0, inten);
        float roadBase = 0.09 + 0.14 * clamp(inten / 26.0, 0.0, 1.0);
        bool isGrass = (aRgb.g > aRgb.r * 1.09 && aRgb.g > aRgb.b * 1.12 && inten < 28.0);
        if (isGrass) {{
          vColor = vec3(0.09, 0.40, 0.22) * (0.60 + 0.40 * shade);
        }} else {{
          float isYellow = smoothstep(0.09, 0.25, 0.5*(aRgb.r + aRgb.g) - aRgb.b) * smoothstep(0.32, 0.55, aRgb.r);
          vec3 markCol = mix(vec3(0.95, 0.97, 0.99), vec3(0.98, 0.85, 0.36), isYellow * 0.85);
          vColor = mix(vec3(roadBase * 0.92, roadBase * 0.95, roadBase * 1.00), markCol, pow(paint, 0.75));
        }}
      }} else {{
        bool isFoliage = (aRgb.g > aRgb.r * 1.05 && aRgb.g > aRgb.b * 1.05 && aPos.z > 0.20);
        bool isWarmObj = (aRgb.r > aRgb.b * 1.34 && aRgb.r > 0.30 && aPos.z < 2.2);
        if (isFoliage) {{
          vColor = mix(vec3(0.08, 0.50, 0.28), vec3(0.26, 0.78, 0.42), clamp(aPos.z / 5.5, 0.0, 1.0)) * (0.64 + 0.36 * shade);
        }} else if (isWarmObj) {{
          vColor = vec3(0.93, 0.72, 0.20) * (0.68 + 0.32 * shade);
        }} else if (aPos.z < 1.30) {{
          vColor = mix(vec3(0.54, 0.30, 0.70), vec3(0.76, 0.52, 0.88), clamp(inten / 38.0, 0.0, 1.0)) * (0.64 + 0.36 * shade);
        }} else {{
          vColor = mix(vec3(0.16, 0.66, 0.68), vec3(0.24, 0.44, 0.88), clamp((aPos.z - 1.30) / 8.0, 0.0, 1.0)) * (0.54 + 0.46 * shade);
        }}
      }}
    }}
    else if (uColorMode == 4) vColor = aRgb;
    else if (uColorMode == 0) vColor = viridis((aPos.z + 0.5) / 6.5);
    else if (uColorMode == 1) vColor = inferno(inten / 65.0);
    else if (uColorMode == 2) {{
      if (aGndN > 0.5) vColor = mix(vec3(0.18,0.48,0.44), vec3(0.98,0.95,0.55), clamp((inten-18.0)/40.0, 0.0, 1.0));
      else vColor = mix(vec3(0.92,0.42,0.22), vec3(0.98,0.78,0.35), clamp(aPos.z/6.0, 0.0, 1.0));
    }} else vColor = uFixedColor;
  }}
`, `
  precision mediump float; varying vec3 vColor; varying float vVisible;
  void main() {{
    if (vVisible < 0.5) discard;
    vec2 p = gl_PointCoord - vec2(0.5);
    if (dot(p, p) > 0.25) discard;
    gl_FragColor = vec4(vColor, 1.0);
  }}
`);

const liveProg = makeProg(`
  attribute vec3 aPos; attribute vec4 aRgba;
  uniform mat4 uMVP; uniform float uLiveSize, uZMin, uZMax;
  uniform int uLiveMode;
  varying vec3 vColor; varying float vVisible;
  void main() {{
    float tag = floor(aRgba.a * 255.0 + 0.5);
    if (aPos.z < uZMin || aPos.z > uZMax) {{
      vVisible = 0.0; gl_Position = vec4(2.0,2.0,2.0,1.0); gl_PointSize = 0.0; return;
    }}
    if (uLiveMode < 2 && tag < 0.5) {{
      vVisible = 0.0; gl_Position = vec4(2.0,2.0,2.0,1.0); gl_PointSize = 0.0; return;
    }}
    vVisible = 1.0;
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = (tag > 2.5) ? (uLiveSize + 0.7) : ((tag > 0.5) ? uLiveSize : max(1.8, uLiveSize * 0.65));
    if (uLiveMode == 0) {{
      if (tag > 2.5) vColor = vec3(0.20, 0.88, 0.58);       // Người: Ngọc lục dịu mắt
      else if (tag > 1.5) vColor = vec3(0.98, 0.44, 0.52);  // Xe cộ: San hô ấm
      else if (tag > 0.5) vColor = vec3(0.98, 0.75, 0.20);  // Rào chắn: Hổ phách
      else vColor = vec3(0.22, 0.78, 0.96);
    }} else {{
      vColor = aRgba.rgb;
    }}
  }}
`, `
  precision mediump float; varying vec3 vColor; varying float vVisible;
  void main() {{
    if (vVisible < 0.5) discard;
    vec2 p = gl_PointCoord - vec2(0.5);
    if (dot(p, p) > 0.25) discard;
    gl_FragColor = vec4(vColor, 1.0);
  }}
`);

const lineProg = makeProg(`
  attribute vec3 aPos; attribute vec3 aCol; uniform mat4 uMVP; uniform float uPtSize; varying vec3 vCol;
  void main() {{ gl_Position = uMVP * vec4(aPos, 1.0); gl_PointSize = uPtSize; vCol = aCol; }}
`, `precision mediump float; varying vec3 vCol; void main() {{ gl_FragColor = vec4(vCol, 1.0); }}`);

const texProg = makeProg(`
  attribute vec3 aPos; attribute vec2 aUV; uniform mat4 uMVP; varying vec2 vUV;
  void main() {{ gl_Position = uMVP * vec4(aPos, 1.0); vUV = aUV; }}
`, `
  precision mediump float; uniform sampler2D uTex; uniform float uAlpha; varying vec2 vUV;
  void main() {{ vec4 t = texture2D(uTex, vUV); gl_FragColor = vec4(t.rgb * 0.85, uAlpha); }}
`);

function uploadCompactCloud(xyzB64, attrB64) {{
  const pos = decodeInt16Meters(xyzB64, 0.005);
  const attr = decodeUint8(attrB64);
  const posBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, posBuf); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  const attrBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, attrBuf); gl.bufferData(gl.ARRAY_BUFFER, attr, gl.STATIC_DRAW);
  return {{ posBuf, attrBuf, count: pos.length / 3 }};
}}
const slamCloud = uploadCompactCloud(SLAM_XYZ_B64, SLAM_ATTR_B64);
const refCloud  = uploadCompactCloud(REF_XYZ_B64,  REF_ATTR_B64);

const livePosBuf = gl.createBuffer();
const liveRgbaBuf = gl.createBuffer();
const liveCache = new Map();
let liveCount = 0;

function uploadLiveSweep(k) {{
  let item = liveCache.get(k);
  if (!item) {{
    const raw = LIVE_SWEEPS[k];
    item = {{
      pos: decodeInt16Meters(raw.xyz_i16, 0.01),
      rgba: decodeUint8(raw.rgba_u8),
      n: raw.n, n_ped: raw.n_ped, n_veh: raw.n_veh, n_mov: raw.n_mov,
    }};
    liveCache.set(k, item);
  }}
  gl.bindBuffer(gl.ARRAY_BUFFER, livePosBuf); gl.bufferData(gl.ARRAY_BUFFER, item.pos, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, liveRgbaBuf); gl.bufferData(gl.ARRAY_BUFFER, item.rgba, gl.DYNAMIC_DRAW);
  liveCount = item.n;
  return item;
}}

function uploadPolyline(pts, rgb) {{
  const arr = new Float32Array(pts.length * 6);
  for (let i = 0; i < pts.length; i++) {{
    arr[i*6]=pts[i][0]; arr[i*6+1]=pts[i][1]; arr[i*6+2]=pts[i][2]+0.35;
    arr[i*6+3]=rgb[0]; arr[i*6+4]=rgb[1]; arr[i*6+5]=rgb[2];
  }}
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
  return {{ buf, count: pts.length }};
}}
const trajSlamBuf = uploadPolyline(META.traj_slam, [0.98, 0.57, 0.24]);
const trajRefBuf  = uploadPolyline(META.traj_ref,  [0.13, 0.83, 0.93]);

const kfDotsArr = new Float32Array(KEYFRAMES.length * 6);
for (let i = 0; i < KEYFRAMES.length; i++) {{
  const p = KEYFRAMES[i].pos;
  kfDotsArr[i*6]=p[0]; kfDotsArr[i*6+1]=p[1]; kfDotsArr[i*6+2]=p[2]+0.55;
  kfDotsArr[i*6+3]=0.95; kfDotsArr[i*6+4]=0.82; kfDotsArr[i*6+5]=0.22;
}}
const kfDotsBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, kfDotsBuf); gl.bufferData(gl.ARRAY_BUFFER, kfDotsArr, gl.STATIC_DRAW);
const frustumBuf = gl.createBuffer();
const activeKfBuf = gl.createBuffer();

const markersArr = new Float32Array([
  META.traj_ref[0][0], META.traj_ref[0][1], 0.6, 0.20, 0.88, 0.55,
  META.traj_ref[META.traj_ref.length-1][0], META.traj_ref[META.traj_ref.length-1][1], 0.6, 0.96, 0.32, 0.38
]);
const markerBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, markerBuf); gl.bufferData(gl.ARRAY_BUFFER, markersArr, gl.STATIC_DRAW);

const gridVerts = [], [x0, x1, y0, y1] = META.extent;
const gx0 = Math.floor(x0/10)*10-10, gx1 = Math.ceil(x1/10)*10+10, gy0 = Math.floor(y0/10)*10-10, gy1 = Math.ceil(y1/10)*10+10;
const gc = [0.16, 0.21, 0.30];
for (let gx = gx0; gx <= gx1; gx += 10) gridVerts.push(gx, gy0, -0.10, ...gc, gx, gy1, -0.10, ...gc);
for (let gy = gy0; gy <= gy1; gy += 10) gridVerts.push(gx0, gy, -0.10, ...gc, gx1, gy, -0.10, ...gc);
gridVerts.push(0,0,0.05, 1,0.3,0.3, 8,0,0.05, 1,0.3,0.3);
gridVerts.push(0,0,0.05, 0.3,0.9,0.4, 0,8,0.05, 0.3,0.9,0.4);
gridVerts.push(0,0,0.05, 0.3,0.6,1, 0,0,8.05, 0.3,0.6,1);
const gridBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridVerts), gl.STATIC_DRAW);
const gridCount = gridVerts.length / 6;

const quadBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([x0,y0,-0.06,0,1, x1,y0,-0.06,1,1, x0,y1,-0.06,0,0, x1,y1,-0.06,1,0]), gl.STATIC_DRAW);
const basemapTex = gl.createTexture(); let texReady = false;
const bmImg = new Image();
bmImg.onload = () => {{
  gl.bindTexture(gl.TEXTURE_2D, basemapTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmImg);
  texReady = true;
}};
bmImg.src = BASEMAP_SRC;

const measureBuf = gl.createBuffer(); let measureMode = false, measurePts = [];
const cam = {{ target: [META.center[0] - 2.0, META.center[1] - 4.0, 0.5], yaw: -0.68, pitch: 0.64, dist: 86.0, lastMVP: null }};
function getEye() {{
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  return [cam.target[0]+cam.dist*cp*Math.cos(cam.yaw), cam.target[1]+cam.dist*cp*Math.sin(cam.yaw), cam.target[2]+cam.dist*sp];
}}

let kfIdx = 0, camViewMode = "front", playTimer = null, followCam = false;
function buildFrustumGeometry(kf) {{
  const [px, py, pz] = kf.pos;
  const z0 = pz + 1.5, yaw = kf.yaw;
  const len = 11.0, halfW = 6.2, halfH = 3.0;
  const fx = Math.cos(yaw), fy = Math.sin(yaw), rx = -fy, ry = fx;
  const cx = px + fx * len, cy = py + fy * len;
  const tl = [cx - rx*halfW, cy - ry*halfW, z0 + halfH];
  const tr = [cx + rx*halfW, cy + ry*halfW, z0 + halfH];
  const br = [cx + rx*halfW, cy + ry*halfW, z0 - halfH*0.55];
  const bl = [cx - rx*halfW, cy - ry*halfW, z0 - halfH*0.55];
  const o  = [px, py, z0], col = [0.98, 0.85, 0.20];
  const segs = [o, tl, o, tr, o, br, o, bl, tl, tr, tr, br, br, bl, bl, tl];
  const arr = new Float32Array(segs.length * 6);
  for (let i = 0; i < segs.length; i++) {{
    arr[i*6]=segs[i][0]; arr[i*6+1]=segs[i][1]; arr[i*6+2]=segs[i][2];
    arr[i*6+3]=col[0]; arr[i*6+4]=col[1]; arr[i*6+5]=col[2];
  }}
  gl.bindBuffer(gl.ARRAY_BUFFER, frustumBuf); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.DYNAMIC_DRAW);
  const dot = new Float32Array([px, py, z0, 0.98, 0.35, 0.55]);
  gl.bindBuffer(gl.ARRAY_BUFFER, activeKfBuf); gl.bufferData(gl.ARRAY_BUFFER, dot, gl.DYNAMIC_DRAW);
}}

function snapToDriverView(kf) {{
  const [px, py, pz] = kf.pos;
  const fx = Math.cos(kf.yaw), fy = Math.sin(kf.yaw);
  cam.target = [px + fx * 14.0, py + fy * 14.0, pz + 1.2];
  cam.yaw = kf.yaw + Math.PI;
  cam.pitch = 0.24;
  cam.dist = 20.0;
}}

function setKeyframe(newIdx) {{
  kfIdx = Math.max(0, Math.min(KEYFRAMES.length - 1, newIdx));
  const kf = KEYFRAMES[kfIdx];
  const live = uploadLiveSweep(kfIdx);
  document.getElementById("sldKf").value = kfIdx;
  document.getElementById("sldKfMini").value = kfIdx;
  document.getElementById("camKfMini").textContent = `(${{kfIdx+1}}/${{KEYFRAMES.length}})`;
  const b64 = (camViewMode === "front") ? kf.front_jpg : kf.grid6_jpg;
  document.getElementById("camImg").src = "data:image/jpeg;base64," + b64;
  document.getElementById("camBadge").textContent = `KF ${{kfIdx+1}}/${{KEYFRAMES.length}} • +${{kf.t_rel_s.toFixed(2)}}s • ${{(camViewMode === "front") ? "FRONT" : "6 Cam 360°"}}`;
  document.getElementById("kfPosText").textContent = `Người ${{live.n_ped}} • Xe ${{live.n_veh}} • Rào ${{live.n_mov}}`;
  buildFrustumGeometry(kf);
  if (followCam) snapToDriverView(kf);
}}

// Điều hướng Tabs bảng trái
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  }};
}});

// Thu gọn / Mở rộng bảng trái
const sidebarEl = document.getElementById("sidebar");
const btnExpandLeft = document.getElementById("btnExpandLeft");
document.getElementById("btnCollapseLeft").onclick = () => {{
  sidebarEl.style.display = "none";
  btnExpandLeft.style.display = "inline-flex";
}};
btnExpandLeft.onclick = () => {{
  sidebarEl.style.display = "flex";
  btnExpandLeft.style.display = "none";
}};

// Thu gọn / Mở rộng thẻ chỉ số góc trên-phải (mặc định đóng)
const hudCard = document.getElementById("hud-card");
const hudArrow = document.getElementById("hudArrow");
document.getElementById("hud-pill").onclick = () => {{
  const open = hudCard.style.display === "block";
  hudCard.style.display = open ? "none" : "block";
  hudArrow.textContent = open ? "▾" : "▴";
}};

// Thu gọn / Mở rộng khung ảnh Camera gốc góc dưới-phải (mặc định mở)
const camPanel = document.getElementById("cam-panel");
const camBody = document.getElementById("camBody");
const camMiniBar = document.getElementById("camMiniBar");
const btnToggleCam = document.getElementById("btnToggleCam");
let camCollapsed = false;
btnToggleCam.onclick = () => {{
  camCollapsed = !camCollapsed;
  camPanel.classList.toggle("collapsed", camCollapsed);
  if (camCollapsed) camPanel.classList.remove("wide");
  else if (camViewMode === "grid6") camPanel.classList.add("wide");
  camBody.style.display = camCollapsed ? "none" : "block";
  camMiniBar.style.display = camCollapsed ? "flex" : "none";
  btnToggleCam.textContent = camCollapsed ? "+" : "−";
}};

let dragMode = 0, lastX = 0, lastY = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => {{
  if (measureMode && e.button === 0) {{ pickGroundPoint(e.clientX, e.clientY); return; }}
  dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1; lastX = e.clientX; lastY = e.clientY;
}});
window.addEventListener("mouseup", () => dragMode = 0);
window.addEventListener("mousemove", e => {{
  if (!dragMode) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY; lastX = e.clientX; lastY = e.clientY;
  if (dragMode === 1) {{ cam.yaw -= dx*0.006; cam.pitch = Math.max(0.05, Math.min(Math.PI*0.495, cam.pitch + dy*0.006)); }}
  else {{
    const s = cam.dist*0.0016, rx=-Math.sin(cam.yaw), ry=Math.cos(cam.yaw), fx=-Math.cos(cam.yaw), fy=-Math.sin(cam.yaw);
    cam.target[0] += (-dx*rx + dy*fx)*s; cam.target[1] += (-dx*ry + dy*fy)*s;
  }}
}});
canvas.addEventListener("wheel", e => {{ e.preventDefault(); cam.dist = Math.max(5, Math.min(350, cam.dist*(1+Math.sign(e.deltaY)*0.11))); }}, {{ passive: false }});
window.addEventListener("keydown", e => {{
  if (e.key === "ArrowRight") setKeyframe(kfIdx + 1);
  else if (e.key === "ArrowLeft") setKeyframe(kfIdx - 1);
}});

function pickGroundPoint(clientX, clientY) {{
  if (!cam.lastMVP) return; const inv = M4.invert(cam.lastMVP); if (!inv) return;
  const rect = canvas.getBoundingClientRect();
  const nx = ((clientX - rect.left)/rect.width)*2-1, ny = 1-((clientY - rect.top)/rect.height)*2;
  const unproj = nz => {{
    const x=inv[0]*nx+inv[4]*ny+inv[8]*nz+inv[12], y=inv[1]*nx+inv[5]*ny+inv[9]*nz+inv[13], z=inv[2]*nx+inv[6]*ny+inv[10]*nz+inv[14], w=inv[3]*nx+inv[7]*ny+inv[11]*nz+inv[15];
    return [x/w, y/w, z/w];
  }};
  const p0 = unproj(-1), p1 = unproj(1), dz = p1[2]-p0[2]; if (Math.abs(dz)<1e-6) return;
  const t = (0.0-p0[2])/dz, hit = [p0[0]+t*(p1[0]-p0[0]), p0[1]+t*(p1[1]-p0[1]), 0.25];
  if (measurePts.length >= 2) measurePts = []; measurePts.push(hit);
  const el = document.getElementById("measureText");
  if (measurePts.length === 1) el.textContent = `Điểm 1: (${{hit[0].toFixed(2)}}, ${{hit[1].toFixed(2)}}) m — Click điểm 2...`;
  else {{
    const d = Math.hypot(measurePts[1][0]-measurePts[0][0], measurePts[1][1]-measurePts[0][1]);
    el.innerHTML = `<b>Khoảng cách: ${{d.toFixed(2)}} m</b><br/>P1(${{measurePts[0][0].toFixed(1)}}, ${{measurePts[0][1].toFixed(1)}}) → P2(${{measurePts[1][0].toFixed(1)}}, ${{measurePts[1][1].toFixed(1)}})`;
  }}
}}

const ui = {{
  slam: document.getElementById("chkSlam"), live: document.getElementById("chkLive"),
  ref: document.getElementById("chkRef"),
  tSlam: document.getElementById("chkTrajSlam"), tRef: document.getElementById("chkTrajRef"),
  frustum: document.getElementById("chkCamFrustum"),
  bg: document.getElementById("chkBasemap"), grid: document.getElementById("chkGrid"),
  liveMode: document.getElementById("liveMode"), liveSize: document.getElementById("sldLiveSize"),
  mode: document.getElementById("colorMode"), zMax: document.getElementById("sldZMax"),
  zMin: document.getElementById("sldZMin"), iMin: document.getElementById("sldIMin"),
  ptSize: document.getElementById("sldPtSize"), bgAlpha: document.getElementById("sldBgAlpha"),
}};
function syncLabels() {{
  document.getElementById("valLiveSize").textContent = parseFloat(ui.liveSize.value).toFixed(1) + " px";
  document.getElementById("valZMax").textContent = parseFloat(ui.zMax.value).toFixed(1) + " m";
  document.getElementById("valZMin").textContent = parseFloat(ui.zMin.value).toFixed(1) + " m";
  document.getElementById("valIMin").textContent = ui.iMin.value;
  document.getElementById("valPtSize").textContent = parseFloat(ui.ptSize.value).toFixed(1) + " px";
  document.getElementById("valBgAlpha").textContent = ui.bgAlpha.value + "%";
  document.getElementById("liveSubBox").style.display = ui.live.checked ? "block" : "none";
  const m = parseInt(ui.mode.value), bar = document.getElementById("legendBar"), lbl = document.getElementById("legendLabels");
  if (m === 5) {{ bar.style.background = "linear-gradient(90deg,#1b2029 0%,#f1f5f9 28%,#a855f7 52%,#22c55e 75%,#3b82f6 100%)"; lbl.innerHTML = "<span>Đường/Vạch</span><span>Bó vỉa</span><span>Cây</span><span>Nhà 3D</span>"; }}
  else if (m === 4) {{ bar.style.background = "linear-gradient(90deg,#ef4444,#eab308,#22c55e,#3b82f6)"; lbl.innerHTML = "<span>6 Camera gốc</span><span>Màu thật 3D</span><span>234 ảnh</span>"; }}
  else if (m === 0) {{ bar.style.background = "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)"; lbl.innerHTML = "<span>-0.5 m</span><span>Độ cao Z</span><span>+6.0 m</span>"; }}
  else if (m === 1) {{ bar.style.background = "linear-gradient(90deg,#140a2e,#731a6e,#d64a40,#fca626,#fcfab6)"; lbl.innerHTML = "<span>0</span><span>Intensity 0.05m</span><span>65+</span>"; }}
  else if (m === 2) {{ bar.style.background = "linear-gradient(90deg,#2e7a70 0%,#2e7a70 50%,#eb6b38 50%,#eb6b38 100%)"; lbl.innerHTML = "<span>Mặt đường</span><span>Cấu trúc</span>"; }}
  else {{ bar.style.background = "linear-gradient(90deg,#fb923c 0%,#fb923c 50%,#38bdf8 50%,#38bdf8 100%)"; lbl.innerHTML = "<span>SLAM</span><span>Ref (ego_pose)</span>"; }}
}}
Object.values(ui).forEach(el => el.addEventListener("input", syncLabels));
syncLabels();

function setActivePreset(id) {{
  ["btnViewHD", "btnViewRGB", "btnViewBEV", "btnViewDriver"].forEach(k => document.getElementById(k).classList.toggle("active", k === id));
}}
document.getElementById("btnViewHD").onclick = () => {{
  followCam=false; document.getElementById("btnFollowCam").classList.remove("active"); setActivePreset("btnViewHD");
  cam.target=[META.center[0]-2.0, META.center[1]-4.0, 0.5]; cam.yaw=-0.68; cam.pitch=0.64; cam.dist=86;
  ui.mode.value="5"; ui.ptSize.value=1.5; ui.bg.checked=false; ui.grid.checked=false; ui.zMax.value=18.0; ui.zMin.value=-2.0; ui.iMin.value=0; syncLabels();
}};
document.getElementById("btnViewRGB").onclick = () => {{
  followCam=false; document.getElementById("btnFollowCam").classList.remove("active"); setActivePreset("btnViewRGB");
  cam.target=[META.center[0], META.center[1], 0.5]; cam.yaw=-0.55; cam.pitch=0.68; cam.dist=96;
  ui.mode.value="4"; ui.ptSize.value=2.0; ui.bg.checked=false; ui.zMax.value=18.0; ui.zMin.value=-2.0; ui.iMin.value=0; syncLabels();
}};
document.getElementById("btnViewBEV").onclick = () => {{
  followCam=false; document.getElementById("btnFollowCam").classList.remove("active"); setActivePreset("btnViewBEV");
  cam.target=[META.center[0],META.center[1],0]; cam.yaw=-Math.PI/2; cam.pitch=Math.PI*0.495; cam.dist=125; ui.ptSize.value=1.5; syncLabels();
}};
document.getElementById("btnViewDriver").onclick = () => {{
  setActivePreset("btnViewDriver"); ui.ptSize.value=2.1; syncLabels(); snapToDriverView(KEYFRAMES[kfIdx]);
}};

document.getElementById("sldKf").addEventListener("input", e => setKeyframe(parseInt(e.target.value)));
document.getElementById("sldKfMini").addEventListener("input", e => setKeyframe(parseInt(e.target.value)));
document.getElementById("btnKfPrev").onclick = () => setKeyframe(kfIdx - 1);
document.getElementById("btnKfNext").onclick = () => setKeyframe(kfIdx + 1);
const btnPlay = document.getElementById("btnKfPlay");
const btnPlayMini = document.getElementById("btnKfPlayMini");
function togglePlay() {{
  if (playTimer) {{
    clearInterval(playTimer); playTimer = null;
    btnPlay.textContent = "▶ Chạy"; btnPlay.classList.remove("active");
    btnPlayMini.textContent = "▶"; btnPlayMini.classList.remove("active");
  }} else {{
    btnPlay.textContent = "⏸ Dừng"; btnPlay.classList.add("active");
    btnPlayMini.textContent = "⏸"; btnPlayMini.classList.add("active");
    playTimer = setInterval(() => setKeyframe((kfIdx + 1) % KEYFRAMES.length), 420);
  }}
}}
btnPlay.onclick = togglePlay;
btnPlayMini.onclick = togglePlay;

document.getElementById("btnCamFront").onclick = () => {{
  camViewMode = "front";
  document.getElementById("btnCamFront").classList.add("active");
  document.getElementById("btnCamGrid6").classList.remove("active");
  camPanel.classList.remove("wide");
  if (camCollapsed) btnToggleCam.click();
  setKeyframe(kfIdx);
}};
document.getElementById("btnCamGrid6").onclick = () => {{
  camViewMode = "grid6";
  document.getElementById("btnCamGrid6").classList.add("active");
  document.getElementById("btnCamFront").classList.remove("active");
  if (camCollapsed) btnToggleCam.click();
  camPanel.classList.add("wide");
  setKeyframe(kfIdx);
}};
const btnFollow = document.getElementById("btnFollowCam");
btnFollow.onclick = () => {{
  followCam = !followCam;
  btnFollow.classList.toggle("active", followCam);
  if (followCam) {{ ui.ptSize.value = 2.1; syncLabels(); snapToDriverView(KEYFRAMES[kfIdx]); }}
}};

const btnMeasure = document.getElementById("btnMeasure");
btnMeasure.onclick = () => {{
  measureMode = !measureMode; measurePts = [];
  btnMeasure.classList.toggle("active", measureMode); canvas.classList.toggle("measure-mode", measureMode);
  document.getElementById("measure-box").style.display = measureMode ? "block" : "none";
  document.getElementById("measureText").textContent = "Chưa chọn điểm nào.";
}};
document.getElementById("btnSnap").onclick = () => {{ renderFrame(); const a=document.createElement("a"); a.download="base_map_3d_hd_snapshot.png"; a.href=canvas.toDataURL("image/png"); a.click(); }};
const modal = document.getElementById("modalOverlay");
document.getElementById("btnRepro").onclick = () => modal.style.display = "flex";
document.getElementById("btnCloseModal").onclick = () => modal.style.display = "none";
modal.addEventListener("click", e => {{ if (e.target === modal) modal.style.display = "none"; }});

setKeyframe(0);

function resize() {{
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(window.innerWidth * dpr), h = Math.floor(window.innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
  gl.viewport(0, 0, canvas.width, canvas.height);
}}
function drawCloud(cloud, mvp, fixedRgb) {{
  gl.useProgram(ptProg);
  const aPos=gl.getAttribLocation(ptProg,"aPos"), aRgb=gl.getAttribLocation(ptProg,"aRgb"), aIntN=gl.getAttribLocation(ptProg,"aIntN"), aGndN=gl.getAttribLocation(ptProg,"aGndN");
  gl.bindBuffer(gl.ARRAY_BUFFER, cloud.posBuf);
  gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER, cloud.attrBuf);
  gl.enableVertexAttribArray(aRgb);  gl.vertexAttribPointer(aRgb,3,gl.UNSIGNED_BYTE,true,5,0);
  gl.enableVertexAttribArray(aIntN); gl.vertexAttribPointer(aIntN,1,gl.UNSIGNED_BYTE,true,5,3);
  gl.enableVertexAttribArray(aGndN); gl.vertexAttribPointer(aGndN,1,gl.UNSIGNED_BYTE,true,5,4);
  gl.uniformMatrix4fv(gl.getUniformLocation(ptProg,"uMVP"),false,mvp);
  gl.uniform1f(gl.getUniformLocation(ptProg,"uPtSize"),parseFloat(ui.ptSize.value));
  gl.uniform1f(gl.getUniformLocation(ptProg,"uZMin"),parseFloat(ui.zMin.value));
  gl.uniform1f(gl.getUniformLocation(ptProg,"uZMax"),parseFloat(ui.zMax.value));
  gl.uniform1f(gl.getUniformLocation(ptProg,"uIMin"),parseFloat(ui.iMin.value));
  gl.uniform1i(gl.getUniformLocation(ptProg,"uColorMode"),parseInt(ui.mode.value));
  gl.uniform3fv(gl.getUniformLocation(ptProg,"uFixedColor"),fixedRgb);
  gl.drawArrays(gl.POINTS, 0, cloud.count);
  gl.disableVertexAttribArray(aRgb);
  gl.disableVertexAttribArray(aIntN);
  gl.disableVertexAttribArray(aGndN);
}}
function drawLiveSweep(mvp) {{
  if (liveCount <= 0) return;
  gl.useProgram(liveProg);
  const aPos=gl.getAttribLocation(liveProg,"aPos"), aRgba=gl.getAttribLocation(liveProg,"aRgba");
  gl.bindBuffer(gl.ARRAY_BUFFER, livePosBuf);
  gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER, liveRgbaBuf);
  gl.enableVertexAttribArray(aRgba); gl.vertexAttribPointer(aRgba,4,gl.UNSIGNED_BYTE,true,0,0);
  gl.uniformMatrix4fv(gl.getUniformLocation(liveProg,"uMVP"),false,mvp);
  gl.uniform1f(gl.getUniformLocation(liveProg,"uLiveSize"),parseFloat(ui.liveSize.value));
  gl.uniform1f(gl.getUniformLocation(liveProg,"uZMin"),parseFloat(ui.zMin.value));
  gl.uniform1f(gl.getUniformLocation(liveProg,"uZMax"),parseFloat(ui.zMax.value));
  gl.uniform1i(gl.getUniformLocation(liveProg,"uLiveMode"),parseInt(ui.liveMode.value));
  gl.drawArrays(gl.POINTS, 0, liveCount);
  gl.disableVertexAttribArray(aRgba);
}}
function drawLines(buf, count, mode, mvp, ptSize=6.0) {{
  gl.useProgram(lineProg); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  const aPos=gl.getAttribLocation(lineProg,"aPos"), aCol=gl.getAttribLocation(lineProg,"aCol");
  gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,24,0);
  gl.enableVertexAttribArray(aCol); gl.vertexAttribPointer(aCol,3,gl.FLOAT,false,24,12);
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg,"uMVP"),false,mvp);
  gl.uniform1f(gl.getUniformLocation(lineProg,"uPtSize"),ptSize);
  gl.drawArrays(mode, 0, count);
}}
function renderFrame() {{
  resize();
  const isHD = parseInt(ui.mode.value) === 5;
  if (isHD) gl.clearColor(0.020, 0.027, 0.043, 1.0);
  else gl.clearColor(0.043, 0.059, 0.090, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  const mvp = M4.mul(M4.perspective(Math.PI/3.6, canvas.width/Math.max(1,canvas.height), 0.5, 1000.0), M4.lookAt(getEye(), cam.target, [0,0,1]));
  cam.lastMVP = mvp;
  if (ui.grid.checked) drawLines(gridBuf, gridCount, gl.LINES, mvp);
  if (ui.bg.checked && texReady) {{
    gl.useProgram(texProg); gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    const aPos=gl.getAttribLocation(texProg,"aPos"), aUV=gl.getAttribLocation(texProg,"aUV");
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos,3,gl.FLOAT,false,20,0);
    gl.enableVertexAttribArray(aUV); gl.vertexAttribPointer(aUV,2,gl.FLOAT,false,20,12);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, basemapTex);
    gl.uniform1i(gl.getUniformLocation(texProg,"uTex"),0);
    gl.uniform1f(gl.getUniformLocation(texProg,"uAlpha"),parseFloat(ui.bgAlpha.value)/100.0);
    gl.uniformMatrix4fv(gl.getUniformLocation(texProg,"uMVP"),false,mvp);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }}
  if (ui.slam.checked) drawCloud(slamCloud, mvp, [0.98, 0.57, 0.24]);
  if (ui.ref.checked)  drawCloud(refCloud,  mvp, [0.22, 0.74, 0.97]);
  if (ui.live.checked) drawLiveSweep(mvp);
  if (ui.tRef.checked)  drawLines(trajRefBuf.buf, trajRefBuf.count, gl.LINE_STRIP, mvp);
  if (ui.tSlam.checked) drawLines(trajSlamBuf.buf, trajSlamBuf.count, gl.LINE_STRIP, mvp);
  if (ui.tRef.checked || ui.tSlam.checked) drawLines(markerBuf, 2, gl.POINTS, mvp, 10.0);
  if (ui.frustum.checked) {{
    drawLines(kfDotsBuf, KEYFRAMES.length, gl.POINTS, mvp, 5.0);
    drawLines(frustumBuf, 16, gl.LINES, mvp);
    drawLines(activeKfBuf, 1, gl.POINTS, mvp, 11.0);
  }}
  if (measurePts.length > 0) {{
    const mArr = new Float32Array(measurePts.length * 6);
    for (let i = 0; i < measurePts.length; i++) {{
      mArr[i*6]=measurePts[i][0]; mArr[i*6+1]=measurePts[i][1]; mArr[i*6+2]=measurePts[i][2];
      mArr[i*6+3]=1.0; mArr[i*6+4]=0.92; mArr[i*6+5]=0.1;
    }}
    gl.bindBuffer(gl.ARRAY_BUFFER, measureBuf); gl.bufferData(gl.ARRAY_BUFFER, mArr, gl.DYNAMIC_DRAW);
    drawLines(measureBuf, measurePts.length, gl.POINTS, mvp, 11.0);
    if (measurePts.length === 2) drawLines(measureBuf, 2, gl.LINES, mvp);
  }}
}}
let frames = 0, lastFpsT = performance.now();
function loop(now) {{
  renderFrame(); frames++;
  if (now - lastFpsT >= 500) {{
    document.getElementById("fpsLabel").textContent = Math.round((frames*1000)/(now-lastFpsT)) + " FPS";
    frames = 0; lastFpsT = now;
  }}
  requestAnimationFrame(loop);
}}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""

    out_html = EVIDENCE_DIR / "base_map_3d_viewer.html"
    out_html.write_text(html, encoding="utf-8")
    BRAVE_DIR.mkdir(parents=True, exist_ok=True)
    brave_html = BRAVE_DIR / "base_map_3d_viewer.html"
    shutil.copy2(out_html, brave_html)
    size_mb = out_html.stat().st_size / (1024 ** 2)
    print(f"Updated clean UI HTML viewer: {out_html} ({size_mb:.2f} MB)")
    print(f"Synced non-hidden copy: {brave_html}")


if __name__ == "__main__":
    main()
