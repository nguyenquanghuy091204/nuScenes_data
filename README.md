# nuScenes Data Exploration & 3D SLAM Base Map (`Team 1 — HDMap Generation`)

Kho lưu trữ mã nguồn, kết quả khai phá thực tế trên bộ dữ liệu **`nuScenes v1.0-mini` + `Map Expansion v1.3`** và trình xem tương tác **3D SLAM Base Map (`640,000` điểm + màu RGB từ 6 camera + `Live LiDAR Sweep`)** chạy hoàn toàn trên CPU.

> **Lưu ý bản quyền dữ liệu:** Dữ liệu thô `nuScenes` (`data/`) **không** được đẩy lên repo này theo điều khoản giấy phép **CC BY-NC-SA 4.0**. Tải trực tiếp từ nguồn chính thức: [nuscenes.org](https://www.nuscenes.org/nuscenes) (`v1.0-mini` & `Map Expansion v1.3`).

---

## 1. Giao diện 3D tương tác (Offline WebGL Viewer)

* File tự chứa 100% offline: [`evidence/base_map_3d_viewer.html`](evidence/base_map_3d_viewer.html) (`17.6 MB`)
* (Mở trực tiếp tại: [[`https://nguyenquanghuy091204.github.io/nuScenes_data/evidence/base_map_3d_viewer.html`]](https://nguyenquanghuy091204.github.io/nuScenes_data/evidence/base_map_3d_viewer.html))
* **Tính năng chính:**
  * Hiển thị **640,000 điểm 3D SLAM** (ghép đủ `382/382` sweeps `LIDAR_TOP` 20 Hz, `Ground 0.05 m` giữ 100% điểm vạch sơn + `Structure 0.10 m`).
  * Chế độ màu **`HD High-Contrast (Dịu mắt)`** & **`Màu thực RGB từ 6 Camera`** (phủ `93.6%`, có Z-buffer & che vật thể động).
  * Khung xem **39 ảnh Camera gốc** (`CAM_FRONT` & lưới `6 Cam 360°`) đồng bộ với **Live LiDAR Sweep** (hiển thị điểm người đi bộ, xe cộ và rào chắn tại đúng thời điểm từng Keyframe).

---

## 2. Kết quả khai phá dữ liệu `nuScenes v1.0-mini` (`scene-0061`)

| 6 Camera đồng bộ (`CAM_*`) | Phép chiếu LiDAR 3D → Camera |
| :---: | :---: |
| ![6 Camera nuScenes](evidence/02a_cameras_6view.png) | ![LiDAR to Camera Projection](evidence/04b_lidar_to_camera_projection.png) |

| Các lớp `Map Expansion v1.3` (`singapore-onenorth`) | Phủ HDMap vector lên `basemap.png` |
| :---: | :---: |
| ![Map Expansion Layers](evidence/07a_basemap_and_hdmap_layers.png) | ![HDMap Overlay](evidence/07b_hdmap_overlay_on_basemap.png) |

---

## 3. Kết quả Base Map 3D SLAM (`KISS-ICP v1.3.0`, CPU-only)

* **Tốc độ CPU (Intel Core i7-1255U):** `25.8 FPS` (`14.79 s` cho 382 sweeps)
* **Quỹ đạo vs `ego_pose` 2D:** `ATE RMSE 2D = 0.136 m` (`Umeyama SE(2) = 0.070 m`), `End-point Drift 2D = 0.091 m (0.10%)`, `Yaw RMSE = 0.081°`, `RPE (1s) = 0.0543 m / 0.091°`. *(Lưu ý: `ego_pose` của nuScenes có `z = 0`, chỉ dùng đối chiếu 2D XY + Yaw.)*
* **Lọc vật thể động:** Loại bỏ `58 / 227` vật thể động (`176,559` điểm bóng ma).
* Chi tiết đầy đủ thông số tái lập & thí nghiệm ablation: [`evidence/08_reproducibility_and_metrics.md`](evidence/08_reproducibility_and_metrics.md)

![Báo cáo tổng hợp SLAM vs Ref](evidence/08_slam_vs_ref_report.png)

| Xác minh lọc vật thể động (Before / After) | Ablation độ phân giải Voxel mặt đường (`0.05 – 0.20 m`) |
| :---: | :---: |
| ![Dynamic Filter](evidence/08b_dynamic_filter_before_after.png) | ![Voxel Ablation](evidence/08c_voxel_ablation.png) |

![Kiểm chứng Camera-to-LiDAR RGB Fusion](evidence/08d_basemap_rgb_and_keyframes.png)

---

## 4. Cấu trúc mã nguồn (`scripts/`)

1. `01_explore_structure.py` — Kiểm tra cấu trúc thư mục và 13 bảng JSON (`01_structure_summary.txt`).
2. `02_visualize_sensors.py` — Trực quan hóa 6 camera, `LIDAR_TOP` BEV và `RADAR_FRONT`.
3. `03_check_sync_and_calib.py` — Kiểm tra timestamp, tần số, intrinsic `K` và extrinsic (`03_sync_and_calib.txt`).
4. `04_pose_and_projection.py` — Quỹ đạo xe ego và kiểm chứng phép chiếu LiDAR 3D → Camera.
5. `05_build_base_map.py` — Thử nghiệm ghép scan cơ bản.
6. `06_explore_maps.py` & `07_visualize_map_expansion.py` — Khai phá bản đồ raster và `Map Expansion v1.3`.
7. `08_build_complete_slam_basemap.py` — Dựng Base Map 3D SLAM Dual-Res (`0.05 m / 0.10 m`), lọc động, tính ATE/RPE/Chamfer & ablation.
8. `08b_colorize_basemap_and_keyframes.py` — Chiếu màu RGB từ 6 camera lên Base Map 3D & trích xuất 39 keyframes.
9. `08c_extract_live_sweeps.py` — Trích xuất lớp `Live LiDAR Sweep` đồng bộ từng keyframe.
10. `09_generate_html_3d_viewer.py` — Xuất trình xem 3D WebGL cục bộ `evidence/base_map_3d_viewer.html`.
