"""
Bước 8 (hoàn chỉnh): Trực quan hóa nuScenes Map Expansion v1.3 trên scene-0061 (singapore-onenorth).
Xuất 2 ảnh báo cáo chất lượng cao (nhẹ RAM vì cắt patch quanh scene trước khi vẽ):
  - evidence/07a_basemap_and_hdmap_layers.png : So sánh song song LiDAR basemap PNG vs Vector HDMap
  - evidence/07b_hdmap_overlay_on_basemap.png : Chồng lớp Vector HDMap + Centerline + Quỹ đạo lên basemap
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
from PIL import Image
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.map_expansion import arcline_path_utils

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nuscenes"
EVIDENCE_DIR = ROOT / "evidence"
EVIDENCE_DIR.mkdir(exist_ok=True)


def draw_poly_layer(ax, nusc_map, tokens, layer_name, **kwargs):
    for tok in tokens:
        rec = nusc_map.get(layer_name, tok)
        ptoks = rec["polygon_tokens"] if "polygon_tokens" in rec else [rec["polygon_token"]]
        for pt in ptoks:
            poly = nusc_map.extract_polygon(pt)
            if poly.is_empty:
                continue
            geoms = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
            for g in geoms:
                xy = np.array(g.exterior.coords)
                ax.add_patch(MplPolygon(xy, closed=True, **kwargs))


def draw_line_layer(ax, nusc_map, tokens, layer_name, **kwargs):
    for tok in tokens:
        rec = nusc_map.get(layer_name, tok)
        line = nusc_map.extract_line(rec["line_token"])
        if line.is_empty:
            continue
        xy = np.array(line.coords)
        ax.plot(xy[:, 0], xy[:, 1], **kwargs)


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATA_DIR), verbose=False)
    scene = nusc.scene[0]
    log = nusc.get("log", scene["log_token"])
    map_name = log["location"]  # singapore-onenorth
    nusc_map = NuScenesMap(dataroot=str(DATA_DIR), map_name=map_name)

    # Thu thập quỹ đạo scene-0061 (20 Hz)
    xs, ys = [], []
    tok = nusc.get("sample", scene["first_sample_token"])["data"]["LIDAR_TOP"]
    while tok != "":
        sd = nusc.get("sample_data", tok)
        t = nusc.get("ego_pose", sd["ego_pose_token"])["translation"]
        xs.append(t[0]); ys.append(t[1])
        tok = sd["next"]
    xs, ys = np.array(xs), np.array(ys)

    # Khung cắt patch quanh quỹ đạo scene-0061 (+25 m lề mỗi phía)
    pad = 25.0
    x_min, x_max = xs.min() - pad, xs.max() + pad
    y_min, y_max = ys.min() - pad, ys.max() + pad
    cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    h, w = y_max - y_min, x_max - x_min
    patch_box = (cx, cy, h, w)
    print(f"Scene: {scene['name']} ({map_name}) | Patch: x=[{x_min:.1f},{x_max:.1f}], y=[{y_min:.1f},{y_max:.1f}]")

    # Đọc & cắt trực tiếp LiDAR HD basemap PNG (nhẹ RAM — không load cả thành phố)
    basemap_path = DATA_DIR / "maps" / "basemap" / f"{map_name}.png"
    res = 0.1  # 10 px/m
    with Image.open(basemap_path) as im:
        W_px, H_px = im.size
        left = max(0, int(x_min / res))
        right = min(W_px, int(x_max / res))
        top = max(0, int(H_px - y_max / res))
        bottom = min(H_px, int(H_px - y_min / res))
        crop = np.array(im.crop((left, top, right, bottom)))
    extent = [left * res, right * res, (H_px - bottom) * res, (H_px - top) * res]
    print(f"Basemap PNG size: {W_px}x{H_px} px | Cropped patch: {crop.shape}")

    # Truy vấn tất cả layer vector trong patch
    layers = [
        "drivable_area", "road_segment", "walkway", "ped_crossing", "stop_line",
        "lane", "lane_connector", "road_divider", "lane_divider", "traffic_light",
    ]
    recs = nusc_map.get_records_in_patch(patch_box, layers, mode="intersect")
    print("Số record vector trong vùng scene-0061:")
    for k, v in recs.items():
        print(f"  - {k:<16}: {len(v)}")

    def render_vectors(ax, alpha_poly=0.45):
        draw_poly_layer(ax, nusc_map, recs["walkway"], "walkway",
                        facecolor="#A8D5BA", edgecolor="#4F8A65", lw=0.6, alpha=alpha_poly)
        draw_poly_layer(ax, nusc_map, recs["drivable_area"], "drivable_area",
                        facecolor="#DCE6F2", edgecolor="#4A6FA5", lw=0.8, alpha=alpha_poly)
        draw_poly_layer(ax, nusc_map, recs["ped_crossing"], "ped_crossing",
                        facecolor="#FFE082", edgecolor="#E6A100", lw=0.8, alpha=min(0.85, alpha_poly + 0.25))
        draw_poly_layer(ax, nusc_map, recs["stop_line"], "stop_line",
                        facecolor="#FF7043", edgecolor="#C62828", lw=1.0, alpha=0.85)
        draw_poly_layer(ax, nusc_map, recs["lane_connector"], "lane_connector",
                        facecolor="none", edgecolor="#7E57C2", lw=0.7, ls="--", alpha=0.7)
        draw_line_layer(ax, nusc_map, recs["road_divider"], "road_divider",
                        color="#D32F2F", lw=1.6, alpha=0.95)
        draw_line_layer(ax, nusc_map, recs["lane_divider"], "lane_divider",
                        color="#1565C0", lw=1.2, ls="-", alpha=0.95)

        # Centerlines từ arcline_path_3 cho cả lane & lane_connector
        for lt in recs["lane"]:
            ap = nusc_map.get_arcline_path(lt)
            if ap:
                poses = np.array(arcline_path_utils.discretize_lane(ap, resolution_meters=1.5))
                ax.plot(poses[:, 0], poses[:, 1], color="#00ACC1", lw=0.9, alpha=0.85)
        for lt in recs["lane_connector"]:
            ap = nusc_map.get_arcline_path(lt)
            if ap:
                poses = np.array(arcline_path_utils.discretize_lane(ap, resolution_meters=1.5))
                ax.plot(poses[:, 0], poses[:, 1], color="#AB47BC", lw=0.9, ls=":", alpha=0.9)

        # Quỹ đạo xe ego
        ax.plot(xs, ys, color="#FFD600", lw=2.8, zorder=10, label=f"Quỹ đạo {scene['name']}")
        ax.plot(xs, ys, color="#111111", lw=1.1, ls="--", zorder=11)
        ax.scatter([xs[0]], [ys[0]], c="lime", s=80, edgecolors="k", zorder=12, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], c="red", s=80, edgecolors="k", zorder=12, label="End")

    # Ảnh 1: Song song LiDAR basemap PNG vs Vector HDMap
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
    axes[0].imshow(crop, cmap="gray", extent=extent, origin="upper")
    axes[0].plot(xs, ys, color="#FFD600", lw=2.2, label=f"Quỹ đạo {scene['name']}")
    axes[0].set_title(f"LiDAR HD Basemap có sẵn\nmaps/basemap/{map_name}.png (0.1 m/px)")
    axes[0].set_xlabel("Global X (m)"); axes[0].set_ylabel("Global Y (m)")
    axes[0].legend(loc="upper right")
    axes[0].set_aspect("equal")

    render_vectors(axes[1], alpha_poly=0.55)
    axes[1].set_xlim(x_min, x_max); axes[1].set_ylim(y_min, y_max)
    axes[1].set_title("Vector HDMap Ground Truth (Map Expansion v1.3)\n+ Centerlines (arcline_path_3) + Topology connectors")
    axes[1].set_xlabel("Global X (m)")
    axes[1].set_aspect("equal")
    axes[1].grid(True, alpha=0.25)

    # Legend tay cho các lớp vector chính
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#DCE6F2", edgecolor="#4A6FA5", label="drivable_area"),
        Patch(facecolor="#A8D5BA", edgecolor="#4F8A65", label="walkway"),
        Patch(facecolor="#FFE082", edgecolor="#E6A100", label="ped_crossing"),
        Patch(facecolor="#FF7043", edgecolor="#C62828", label="stop_line"),
        Line2D([0], [0], color="#D32F2F", lw=2, label="road_divider"),
        Line2D([0], [0], color="#1565C0", lw=1.6, label="lane_divider"),
        Line2D([0], [0], color="#00ACC1", lw=1.3, label="lane centerline"),
        Line2D([0], [0], color="#AB47BC", lw=1.3, ls=":", label="lane_connector"),
        Line2D([0], [0], color="#FFD600", lw=2.8, label=f"ego ({scene['name']})"),
    ]
    axes[1].legend(handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.92)
    fig.tight_layout()
    out1 = EVIDENCE_DIR / "07a_basemap_and_hdmap_layers.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print(f"Saved: {out1}")

    # Ảnh 2: Overlay trực tiếp Vector HDMap lên LiDAR HD Basemap PNG
    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    ax.imshow(crop, cmap="gray", extent=extent, origin="upper")
    render_vectors(ax, alpha_poly=0.22)
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
    ax.set_title(f"Overlay Vector HDMap v1.3 lên LiDAR HD Basemap — {scene['name']} ({map_name})")
    ax.set_xlabel("Global X (m)"); ax.set_ylabel("Global Y (m)")
    ax.set_aspect("equal")
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    out2 = EVIDENCE_DIR / "07b_hdmap_overlay_on_basemap.png"
    fig.savefig(out2, dpi=160)
    plt.close(fig)
    print(f"Saved: {out2}")


if __name__ == "__main__":
    main()
