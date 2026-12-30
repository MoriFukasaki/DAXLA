# Xử lý dataset video thô: panorama ổn định + YOLO

Dự án hiện chỉ chạy trên máy bằng Python. Không cần web, Render, Neon, Node.js, worker hoặc email. Các thành phần web cũ đã được chuyển vào `backups/camroom-web-*` (ngoài Git); dataset, model, báo cáo và kết quả cũ được giữ nguyên.

## Chuẩn bị dataset

Mỗi lượt quay đặt trong một thư mục riêng, mỗi slot chỉ có một video:

```text
inputs/
  cam-1.mp4
  cam-2.mp4
  cam-3.mp4
```

Tên tải xuống như `cam-01-<hex-id>.mp4` cũng dùng được. Hỗ trợ 1–10 camera, .mp4/.webm/.mov/.mkv, video ngang/dọc và FPS khác nhau. Slot lớn nhất ở bên trái, slot nhỏ nhất bên phải; với 3 máy là CAM 3 trái – CAM 2 giữa – CAM 1 phải. Không để hai video cùng slot trong cùng lượt. Các nguồn cần bắt đầu cùng thời điểm thực và có vùng nhìn chồng lấp.

## Chạy

Trong PyCharm, mở terminal tại thư mục dự án:

```powershell
.\AutoBoxes.cmd
# Hoặc
.\.venv\Scripts\python.exe auto_boxes.py --stitch

# Xử lý thư mục khác, giữ nguyên inputs hiện tại
.\AutoBoxes.cmd --input-dir "D:\Dataset\Luot-01"

# Chạy thử 2 giây; không giới hạn thời lượng khi bỏ --seconds
.\AutoBoxes.cmd --input-dir "D:\Dataset\Luot-01" --seconds 2

# Làm việc ở độ phân giải thấp hơn để giảm CPU/RAM
.\AutoBoxes.cmd --analysis-size 800
```

Giữ model tin cậy tại `models/yolov8s-worldv2.pt`. Môi trường core dùng `requirements.txt`; môi trường nhận diện dùng `requirements-yolo.txt`. Mã giữ cơ chế tìm `.venv`, `.venv-yolo` và đường dẫn `.yolo-python` hiện có. Không cần `.env`. Các môi trường và model đã có trên máy này không bị thay đổi.

## Luồng xử lý

1. Đọc và kiểm tra thời gian/khung hình thực sự giải mã được; dùng khoảng thời gian chung của các nguồn.
2. Tự tìm đặc trưng chồng lấp, kiểm tra phép ghép qua nhiều thời điểm và khử rung. Ghép không đáng tin cậy sẽ báo lỗi; không dùng ma trận mẫu để ép ghép.
3. Cân màu, hòa đường nối, cắt vùng biên không hợp lệ và xuất panorama không âm thanh.
4. Nhận diện trên từng camera gốc rồi chiếu bounding box sang panorama bằng đúng phép biến đổi, thời gian và vùng ảnh giữ lại khi ghép.
5. Theo dõi ngắn hạn để giảm box nhấp nháy, loại box trùng; dự đoán qua khoảng hụt không quá 0,15 giây được vẽ nét đứt và ghi `pred`. Nhãn xe chưa chắc được ghi `vehicle?`.

Mặc định AutoBoxes làm việc ở cạnh dài tối đa 1280 pixel. `--analysis-size` cho phép 320–1920; giá trị lớn hơn giữ nhiều chi tiết hơn nhưng tốn CPU/RAM. Không tự phóng đại thêm chi tiết không có trong nguồn.

## Kết quả

Mỗi lần chạy tạo thư mục mới `outputs/boxes/<thời gian>-<mã>/`, in đường dẫn trong terminal:

- `panorama.mp4`: panorama chưa vẽ box.
- `boxes.mp4`: video thành phẩm có box.
- `boxes.csv`: các quan sát, lớp, điểm tin cậy, tọa độ, ID theo dõi và trạng thái observed/predicted.
- `panorama.report.json`, `boxes.detection.json`: thông số và giới hạn xử lý.
- `panorama.projection.json`, `panorama.projection.npz`: phép chiếu đã đo của lượt đó; giữ cùng panorama và các nguồn được tham chiếu nếu muốn chạy nhận diện lại.

Video nguồn và kết quả cũ không bị ghi đè. Điểm như `car 0.46` là điểm mô hình, không phải độ chính xác đã được đo. ID theo dõi không phải số lượng xe/người duy nhất.

Chỉ chạy nhận diện lại trên một panorama đã có:

```powershell
.\AutoBoxes.cmd "D:\KetQua\panorama.mp4"
```

Nếu panorama có sidecar phép chiếu hợp lệ và nguồn gốc còn nguyên, dùng nhận diện trên camera gốc. Video cũ không có sidecar dùng nhận diện toàn ảnh + các ô chồng lấp rồi theo dõi. Nguồn/sidecar bị đổi sẽ bị báo lỗi, không thay bằng phép chiếu giả.

## Giới hạn

Camera cần cố định, chỉ rung nhẹ và có đủ vùng nhìn chung. Chưa tự đồng bộ âm thanh hoặc sửa lệch thời điểm bắt đầu/clock drift. Parallax, cây che, xe rất nhỏ, chuyển động lớn, rolling shutter và đối tượng đi qua đường ghép vẫn có thể gây méo, bỏ sót hoặc sai nhãn. Khung hình đuôi lỗi nhẹ được loại theo timestamp; tệp hỏng nặng bị từ chối. Nhận diện trên từng camera và khử rung có thể chậm hơn thời lượng video nhiều lần trên CPU. Chưa có phép đo precision/recall bằng dữ liệu gán nhãn.

## Kiểm tra và GitHub

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_publish.py
```

`inputs`, `models`, `outputs`, `output1`, `backups`, môi trường ảo và khóa cục bộ được loại khỏi Git. `data` và `verification` là dữ liệu/kết quả thử nghiệm cũ được giữ lại, không tham gia chạy mặc định. Không nén cả workspace để đăng công khai; chỉ đưa mã nguồn đã kiểm tra lên Git.
# DAXLA


## Minimap bãi xe

Đánh dấu ô đỗ một lần và xuất bản đồ cùng video, vị trí người/xe và ba trạng thái ô đỗ. Xem [MINIMAP.md](MINIMAP.md). Bản nháp và video thử nằm trong `outputs/parking/` (không đưa lên Git).
