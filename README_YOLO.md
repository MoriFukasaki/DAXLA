# Nhận diện người và phương tiện

Luồng chuẩn và cách chạy dataset thô nằm trong [README.md](README.md). Chạy `AutoBoxes.cmd` để tự ghép video trong `inputs` rồi nhận diện; hoặc truyền đường dẫn panorama để chỉ nhận diện.

Model cục bộ: `models/yolov8s-worldv2.pt`. Mặc định các lớp là person, bicycle, car, motorcycle; tùy chọn `--classes` nhận ID lớp COCO, `--confidence` đặt ngưỡng khởi tạo track.

Với panorama mới, mô hình nhìn ảnh camera gốc và chiếu box bằng hình học đã đo. Với video cũ không có sidecar, dùng nhận diện theo ô. Điểm hiển thị là điểm mô hình (được làm mượt khi theo dõi), không phải độ chính xác đã kiểm chứng. `vehicle?` là xe chưa chắc lớp; `pred`/nét đứt là dự đoán ngắn hạn. CSV giữ ID track và trạng thái để phân biệt các trường hợp này.
