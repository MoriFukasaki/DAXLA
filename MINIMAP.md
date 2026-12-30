# Bản đồ chuẩn của chủ bãi và cảnh báo đỗ xe

## Bố cục hiện tại

Dùng đúng sơ đồ chủ bãi cung cấp, không tạo ô hợp lệ từ vị trí xe đang đỗ:

- A01–A06: 6 ô sát tòa nhà phía trên bên trái.
- B01–B03, cây, B04–B06. Hai ô B02 và B03 nhìn rõ. Vùng phía sau và phía phải có nhãn VP1, VP2, VP3.
- C01–C17: 17 ô ở phía trên của cụm xe giữa sân.
- D03, cây, D04–D07, cây, D08–D10, cây, D12–D14, cây, D16–D17.
- Năm vị trí cây nằm ngoài 42 ô đỗ. Sáu ô C05, C06, C10, C11, C12, C17 bị tán cây che vẫn thuộc 42 ô nhưng luôn UNKNOWN.

Cấu hình dùng khi chạy AutoBoxes là `configs/huce-parking.json`. Bản chỉnh trên máy dùng `outputs/parking/site-b.json`. Ranh giới trên ảnh là ước lượng cho cảnh đã căn.

## Xem và chỉnh

Nhấp đúp `MiniMap.cmd`, hoặc:

```powershell
.\MiniMap.cmd edit --config "outputs/parking/site-b.json"
```

Danh sách 42 ô và bố cục map được khóa. Để chỉnh vùng tương ứng trong video:

1. Chọn **Căn lại ô trên ảnh** ở ô cần sửa.
2. Bấm các góc theo vòng, tạo đa giác lồi, rồi **Hoàn tất vùng**.
3. Kiểm tra đường bao, chọn **Xác nhận ô đúng**. Lúc bạn tự xác nhận, hình học ô được đánh dấu đã kiểm tra để hỗ trợ cảnh báo lấn ô.
4. Chỉ chọn **Nhìn rõ** khi quan sát được đủ vùng; không chọn cho ô bị tán cây che. Một vùng không nhìn đủ vẫn có thể báo có xe khi đang thấy xe rõ, nhưng không được báo trống chỉ vì YOLO bỏ sót.
5. Bấm **Lưu và tạo video minimap**, giữ terminal mở tới khi hoàn thành.

Công cụ chỉ chạy cục bộ tại 127.0.0.1. Không cần Render hay dịch vụ cloud.

## Trạng thái

- AVAILABLE / xanh nhạt khi ô nhìn rõ và không có xe được gán trong chế độ box_presence.
- OCCUPIED / hồng ngay khi xe được gán vào ô.
- UNKNOWN / xám: thiếu bằng chứng, bị che, chưa căn hoặc nằm ngoài khung camera. UNKNOWN không phải chỗ trống.
- TREE / gạch chéo xanh sẫm: vị trí cây loại trừ khỏi bãi đỗ; không nằm trong tổng 42 ô.

Các ô B02, B03 và D08 được đánh dấu nhìn rõ. Xe trong vùng cấm bên trái cây đa hiện VP đỏ ngay trên ảnh và bản đồ theo vị trí thực tế. Nhãn VP không chiếm ô và độc lập với sự kiện dừng đủ 10 giây.

## Cảnh báo đỗ sai

- Xe ô tô/xe máy phải có phát hiện thật đủ tin cậy, đứng gần cùng vị trí ít nhất 10 giây.
- Vùng bên trái cây đa, lối đi phía trên và đường phía trước được cấu hình không đỗ xe.
- Xe đi qua, người đi bộ và khung dự đoán không lập tức tạo cảnh báo.
- Quy tắc lấn nhiều ô chỉ chạy khi các ô liên quan đã được kiểm tra hình học. Không dùng toàn thân xe bị méo trong panorama để mặc định kết luận lấn ô.
- Quy tắc ngoài mọi ô cần thêm `reviewedParkingCoverage` với hình học đã kiểm tra. Không xem mọi pixel trắng trên map là một vùng cấm được định vị chính xác.
- Vùng cây có thể thêm vào `forbiddenZones` với `kind: tree` sau khi căn vùng tương ứng trong ảnh. Bốn khoảng cây hiện đã loại khỏi số chỗ hợp lệ; chưa ép báo vi phạm ở mép cây khi tọa độ còn chưa chắc.

Mọi kết quả mang nhãn **suspected_violation**: nghi vi phạm quy định bãi, cần xem ảnh/video bằng chứng. Chưa nhận diện biển số hay danh tính xe. Dừng tạm do giao thông, sai box hoặc sai căn hình học vẫn có thể gây cảnh báo nhầm.

## Kết quả

- `outputs/parking/zoom-tree/banyan-vp/minimap.mp4`: video mới, đúng bố cục chuẩn.
- `map-base.png`, `map-latest.png`, `preview.jpg`: nền và ảnh xem nhanh.
- `occupancy.csv`: trạng thái từng ô theo thời gian.
- `availability-summary.json`: tổng 42 ô, số khả dụng, có xe và chưa xác định tại cuối video; cây đếm riêng.
- `parking-events.json`, `parking-events.csv`: loại cảnh báo, thời điểm, vùng và ảnh bằng chứng.
- `parking-alert-0001.jpg`...: ảnh đầu tiên khi đạt điều kiện cảnh báo.
- `minimap.report.json`: dữ liệu nguồn, cấu hình và giới hạn.

CSV thử hiện có là kết quả nhận diện lịch sử. Hai panorama tương ứng đã kiểm tra SHA-256 giống nhau; lần này không chạy/đánh giá lại YOLO trên toàn dataset. Model còn bỏ sót nhiều xe nên nhiều ô vẫn UNKNOWN. Đừng dùng số ô hồng như tổng số xe thật trong bãi.

## Video/dataset mới

```powershell
.\AutoBoxes.cmd "D:/Dataset/panorama.mp4" --parking-config "configs/huce-parking.json" --accept-parking-scene
```

Chỉ dùng cờ chấp nhận cảnh mới khi đã kiểm tra camera, crop, kích thước và hình học không đổi. Nếu bố trí khác phải căn lại. CSV mới có hash ràng buộc với video; không dùng CSV của video khác.

Tạo cấu hình trắng cho cảnh mới:

```powershell
.\MiniMap.cmd init --video "D:/Dataset/panorama.mp4" --config "outputs/parking/bai-moi.json"
```

Nhập một sơ đồ ô chữ nhật khác:

```powershell
.\.venv\Scripts\python.exe parking_layout.py --diagram "D:/Dataset/so-do.png" --output "outputs/parking/so-do-moi.json"
```

Bộ nhập hiện đọc các ô xám hình chữ nhật rõ ràng, không phải bộ hiểu mọi loại bản vẽ. Sau nhập vẫn cần gắn từng dãy/ô vào ảnh camera. `parking_autolayout.py` chỉ đề xuất vị trí xe đang hiện hữu; không dùng nó để thay danh sách ô hợp lệ của chủ bãi.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe scripts/check_publish.py
```

Dữ liệu riêng, hình bãi xe, cấu hình và thành phẩm nằm trong `outputs/` và không được đưa lên GitHub. Không thay đổi video nguồn.

## Bounding box và minimap hiển thị đồng thời

Video mới luôn vẽ toàn bộ box nhận diện có trong CSV lên panorama bên trái; minimap bên phải dùng chính danh sách box ở cùng frame/timestamp. Không ghép một video box khác thời gian vào bản đồ.

- Mã như C08, D09 trên box trùng với mã ô trên map. Điểm nhỏ ở cạnh dưới box là vị trí tham chiếu dùng để gán ô.
- Box hồng: có phát hiện đủ tin cậy và ô tương ứng đang OCCUPIED. Box vàng: trạng thái hoặc phép gán còn chưa chắc. Box người xanh lá. Khung dự đoán vẽ nét đứt và có chữ pred.
- BAY?: sát ranh giới, chồng nhiều vùng hoặc chưa đủ bằng chứng gán một ô. Các ô liên quan được giữ UNKNOWN nếu chưa có bằng chứng xe khác; không ép gán sang ô gần nhất.
- NO BAY: vị trí box chưa nằm trong vùng ô đã gắn với camera. Không tự đồng nghĩa vi phạm; cảnh báo đỗ sai vẫn cần vùng cấm và đứng yên đủ lâu.
- Ô trống được vẽ đường bao và nhãn như D08 FREE trên ảnh video. Đây là vùng đỗ, không phải một bounding box xe giả.
- `box-bay-links.csv` lưu từng box, frame/thời gian, lớp/điểm, mã ô, ứng viên và trạng thái ô để đối chiếu.

Vị trí vẫn có sai số vì bbox không phải vệt bánh xe hoặc mô hình 3D. Gán đúng từng ô cần căn các đường bao source-camera chính xác. Không dùng toàn thân xe bị kéo phối cảnh để khẳng định lấn vạch. Xe bị mô hình bỏ sót vẫn có thể làm kết quả thiếu; không thấy box không phải bằng chứng chắc chắn ô trống.

Bản xuất kết hợp hiện tại: `outputs/parking/owner-boxes-map-refined/minimap.mp4`.

Nếu hai box ô tô khác nhau cùng bị gán một ô, hệ thống đánh dấu liên kết `conflict` và giữ ô UNKNOWN thay vì trình bày một phép gán chắc chắn. Đây có thể là vùng camera căn sai hoặc xe đỗ chung/lấn ô, cần xem lại hình học.

## Đã sửa lỗi chọn nhầm CSV cũ

Bản ghép map trước đây dùng CSV raw lịch sử, ít box hơn luồng tiled + theo dõi đã cải tiến. Cấu hình mặc định hiện yêu cầu `tiled_temporal` hoặc `source_projected_temporal`, có hash ràng buộc video và đủ metadata; không tự lùi về raw/legacy.

Người dùng đã chọn kiểm tra đoạn ngắn trước. Nguồn hiện tại là 300 khung đầu (10 giây ở 30 FPS) của lần nhận diện cải tiến thực sự, lưu ở `outputs/parking/modern-preview-10s/boxes.csv`. Lượt chạy toàn bộ đã được dừng; đây KHÔNG phải kết quả đầy đủ cho video gần 70 giây.

```powershell
.\MiniMap.cmd render --video "outputs/boxes/20261228-162036-1oitvo9a/panorama.mp4" --detections "outputs/parking/modern-preview-10s/boxes.csv" --config "outputs/parking/site-b.json" --output "outputs/parking/modern-test-moi" --seconds 10
```

Nút tạo video trong giao diện cũng dùng `previewSeconds: 10`. Không thêm cờ `--allow-unverified-detections` để lách kiểm tra nguồn mới. Nếu dùng đoạn CSV ngắn cho cả video, chương trình phải từ chối; muốn chạy đầy đủ cần nhận diện đầy đủ trước.

Bản xem đúng nguồn: `outputs/parking/owner-modern-preview/minimap.mp4`. So sánh cùng 60 khung đầu: CSV cũ trung bình 20,8 box/khung, nguồn cải tiến 34,0 box/khung. Đây là so sánh độ phủ hiển thị, không phải số đo accuracy hoặc số xe duy nhất.

## Chế độ đơn giản theo yêu cầu: có box xe là chiếm ô

Cấu hình hiện dùng `occupancyMode: box_presence`:

- Mỗi box xe được gắn vào ô chứa điểm cạnh dưới, hoặc ô có phần giao vùng chân box lớn nhất. Không chờ điểm tin cậy bổ sung, thời gian đứng yên hoặc xác nhận nhiều khung.
- Bao gồm box `vehicle?` và box dự đoán đang được hiển thị. Cứ box được gắn vào ô là ô chuyển OCCUPIED ngay trong cùng khung.
- Nhiều box cùng ô vẫn chỉ chiếm một ô, không chuyển UNKNOWN do xung đột.
- Box người không chiếm ô đỗ. Box ngoài vùng ô không tạo ô mới; các vị trí cây tiếp tục bị loại.
- Khi không có box xe: ô được cấu hình nhìn rõ chuyển trống, ô khuất/chưa có vùng camera vẫn UNKNOWN. Không đổi trạng thái vùng cây thành chỗ trống.
- Đây là quy tắc hiển thị theo box, không phải khẳng định xe đã đứng yên hoặc nhận diện chắc chắn. Cảnh báo đỗ sai vẫn dùng quy tắc riêng.

Bản xem 10 giây mới: `outputs/parking/owner-box-presence/minimap.mp4`. Không chạy lại YOLO, dùng đúng 11.002 box của nguồn cải tiến đã xuất.

## Đã sửa lỗi lọc mất xe yếu ở bước tạo track

Chẩn đoán trên hai khung thật cho thấy YOLO vẫn trả box xe giữa khoảng x=115..226, điểm 0,16–0,17, và bước loại trùng vẫn giữ box. Ngưỡng tạo track cũ 0,25 làm nó không xuất hiện trong CSV/video.

Luồng hiện tại cho xe điểm thấp từ 0,12 tạo track khi có 3 quan sát liên tiếp. Box đơn lẻ không được giữ lâu, điểm không bị nâng giả và vẫn hiện vehicle? nếu chưa chắc lớp. Hai xe cạnh nhau được giữ thành hai box riêng. Quy tắc map box_presence vẫn là có box xe gắn vào ô thì chiếm ngay.

Bản kiểm tra trước đây: `outputs/parking/owner-two-car-fix-v2/minimap.mp4` (2 giây), nguồn `outputs/parking/weak-track-fix/boxes-valid.csv`. Đây là dữ liệu cũ, không phải xử lý lại toàn bộ video gần 70 giây.

## Quy tắc sức chứa: một ô tối đa một xe

Phép gán hiện thực hiện đồng thời theo ma trận vị trí (một-một), không chọn ô độc lập cho từng box:

- Một xe chỉ nhận một ô, một ô chỉ nhận tối đa một xe trong cùng khung.
- Box trùng cùng xe không chiếm thêm ô; vẫn có thể nhìn thấy box đó với nhãn DUP để kiểm tra.
- Chỉ xét ô có giao hình học với vùng chân xe/điểm cạnh dưới. Không đẩy xe sang ô xa chỉ vì ô đó còn trống.
- Nếu hai xe thực sự tranh một ô nhưng không có ô lân cận phù hợp, giữ một xe được gán, xe còn lại hiện BAY? để kiểm tra ranh giới hoặc việc đỗ sai.
- Trên map, xe đã gán được vẽ một dấu riêng phía trên nhãn ô; không còn nhiều dấu xe trong cùng ô. Người đi bộ vẫn là dấu xanh riêng, không tính vào sức chứa xe.
- Quy tắc có box xe là chiếm ngay vẫn áp dụng cho xe đã được gán ô.

Bản kiểm tra trước đây: `outputs/parking/owner-one-car-per-bay-v2/minimap.mp4` (2 giây, không chạy lại YOLO).

## Bản hiện tại

`outputs/parking/zoom-tree/banyan-vp/minimap.mp4` dùng 60 khung từ `outputs/parking/zoom-tree/boxes.csv`. Cột zoneId và zoneLabel trong box-bay-links.csv cho biết vị trí và nhãn vùng cấm.
