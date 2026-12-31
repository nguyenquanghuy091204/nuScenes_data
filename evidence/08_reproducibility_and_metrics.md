# Bảng Thông số Tái lập & Kiểm chứng Base Map 3D SLAM (`scene-0061`)

## 1. Cấu hình tái lập (Reproducibility)
| Tham số | Giá trị thực tế |
| :--- | :--- |
| **Dataset & Sequence** | `nuScenes v1.0-mini` — `scene-0061` (`singapore-onenorth`, `382` sweeps `LIDAR_TOP` 20 Hz) |
| **Thuật toán & Phiên bản** | `KISS-ICP v1.3.0` (chạy CPU Intel i7-1255U, `25.8 FPS`, `14.79 s`) |
| **Tham số KISS-ICP** | `min_range = 2.2 m`, `max_range = 55.0 m`, `voxel_size = 0.5 m`, `deskew = False` *(do `.pcd.bin` nuScenes không lưu timestamp từng điểm)* |
| **Hệ tọa độ & Hiệu chuẩn** | Đưa từng frame qua `T_ego_from_lidar` (`calibrated_sensor.json`, quaternion `[w,x,y,z]`) vào hệ `ego`; căn chỉnh pose khởi đầu `k=0` trùng `ego_pose[0]` |
| **Lọc vật thể động** | Nội suy tuyến tính 3D bbox từ `sample_annotation` cho `58/227` vật thể động (`moving` hoặc dịch chuyển > `0.6 m`), margin `+0.35 m` → lọc `176,559` điểm (`1.83%`) |
| **Tích lũy & Dual-Res Voxel** | Ghép mỗi 2 sweeps (`382` sweeps) → tách mặt đất bám độ dốc quỹ đạo (`|dz - offset| < 0.22 m`) → **Ground `0.05 m`** (`1,529,485` đ) + **Structure `0.15 m`** (`1,028,775` đ, lọc SOR `nb=12, std=2.8`) |

## 2. Kết quả đánh giá quỹ đạo & lưu ý về `ego_pose`
> **Lưu ý khoa học bắt buộc:** `ego_pose` trong nuScenes được sinh từ localization 2D trên bản đồ LiDAR và luôn đặt **`z = 0.0`**. Do đó, `ego_pose` **chỉ được dùng làm mốc tham chiếu 2D (XY + Yaw)**, **không phải ground truth 6-DoF 3D độc lập** (chênh lệch ATE 3D = `0.771 m` chủ yếu do KISS-ICP ước lượng cả độ dốc thực tế theo trục Z).

| Chỉ số | Giá trị thực đo |
| :--- | :---: |
| Quãng đường Ref / SLAM | `91.31 m` / `91.21 m` |
| **ATE RMSE 2D** (neo pose khởi đầu) | **`0.136 m`** (Max: `0.244 m`) |
| **ATE RMSE 2D** (căn chỉnh SE(2) Umeyama) | **`0.070 m`** |
| **End-point Drift 2D** | **`0.091 m`** (**`0.10%`** quãng đường) |
| **Rotation Error (Yaw RMSE / Max)** | **`0.081°`** / `0.224°` |
| **RPE 1 frame (50 ms)** — Trans / Rot | **`0.0120 m`** / **`0.049°`** |
| **RPE 20 frames (1.0 s)** — Trans / Rot | **`0.0543 m`** / **`0.091°`** |
| **Chamfer Distance** (SLAM vs Ref, voxel `0.15 m`) | Mean **`0.404 m`** (P95: `1.65 m`) |
| **Độ phẳng mặt đường** (`std dz` vùng `< 8 m` quanh quỹ đạo) | **`0.1113 m`** |

## 3. Thí nghiệm Ablation độ phân giải Voxel lớp mặt đường
| Voxel Size | Số điểm mặt đường | Điểm phản xạ cao (`intensity ≥ 35`, vạch sơn) | Tỷ lệ giữ điểm vs `0.05 m` |
| :---: | :---: | :---: | :---: |
| `0.05 m` | `1,529,485` | `224,250` | `100.0%` |
| `0.10 m` | `475,490` | `57,075` | `31.1%` |
| `0.12 m` | `340,334` | `39,109` | `22.3%` |
| `0.20 m` | `126,659` | `12,155` | `8.3%` |

## 4. Ảnh bằng chứng đi kèm
* `08_slam_vs_ref_report.png` — Tổng hợp quỹ đạo, overlay `basemap.png`, độ cao Z & Intensity mặt đường `0.05 m`
* `08b_dynamic_filter_before_after.png` — So sánh Trước / Điểm bị loại / Sau lọc vật thể động
* `08c_voxel_ablation.png` — So sánh trực quan 4 mức voxel (`0.05 / 0.10 / 0.12 / 0.20 m`)
* `base_map_3d_viewer.html` — Trình xem 3D tương tác cục bộ (100% offline WebGL)
