# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (Ultralytics `8.4.215`, PyTorch `2.14.1+cu130`; cấu hình train cố định qua các vòng: `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh trong `labels/test.xml` với tổng 102 box, gồm `car`: 87 box, `truck`: 5 box, `pedestrian`: 10 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Sinh danh sách 20 ảnh ban đầu từ `data/pool/images/` bằng `python tools/al.py init` (lưu tại `selections/round0.txt`, từ `d19_002.jpg` đến `d19_278.jpg`). Lý do là để chọn ngẫu nhiên có kiểm soát các khung hình khác nhau và đảm bảo các ảnh cùng đoạn ghi cách nhau ≥ 3 giây, giúp tập khởi đầu đa dạng bối cảnh và tránh trùng lặp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Tuân thủ thống nhất `docs/GUIDELINE.md` cho cả bộ test và các vòng train: chỉ gán box có chiều cao ≥ 16 px trên ảnh gốc 480 × 300 (loại bỏ các box nhỏ hơn ngưỡng), ôm sát phần nhìn thấy (tính cả gương/cản/bánh xe, bỏ bóng đổ), và bỏ qua xe buýt, xe đạp, xe máy cùng người ngồi trên xe.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.458 | 0.735 | 0.706 | 0.720 | 0.803 | 0.078 | 0.492 |
| round0 | 20 | 0.409 | 0.845 | 0.696 | 0.763 | 0.833 | 0.064 | 0.331 |
| round1 | 35 | 0.506 | 0.826 | 0.745 | 0.784 | 0.885 | 0.100 | 0.532 |
| round2 | 50 | 0.518 | 0.804 | 0.804 | 0.804 | 0.887 | 0.033 | 0.633 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 52 / 3 / 3 / 10 / 7 | `d19_243.jpg` (`uncertainty = 0.9831`, `boxes_conf_005 = 7` trong `results/round0/scores.csv`): ảnh có nhiều xe ở xa kích thước nhỏ và xếp gần nhau (6 box `car` trong `prelabels/round1.xml`), khiến model có độ tin cậy thấp và phân vân ranh giới box. |
| round2 | 15 / 15 | 45 / 0 / 0 / 2 / 2 | `d19_088.jpg` (`uncertainty = 0.9220`, `boxes_conf_005 = 6` trong `results/round1/scores.csv`): ảnh có nhiều xe ở xa và xe bị cắt ở mép phải khung hình (box `464.44–479.97` và box nhỏ ở xa `321.64–344.35` trong `prelabels/round2.xml`, trong đó 1 box nhỏ bị xóa khi duyệt), khiến model phân vân giữa vật thể nhỏ và nhiễu nền. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Sau vòng 2 (50 ảnh train), `mAP50` tăng từ `0.458` (baseline) lên `0.518` (+0.060), `F1` tăng từ `0.720` lên `0.804` (+0.084), `Precision` tăng từ `0.735` lên `0.804` và `Recall` tăng từ `0.706` lên `0.804`. Theo từng lớp, `AP50 car` tăng từ `0.803` lên `0.887` (+0.084), `AP50 pedestrian` tăng từ `0.492` lên `0.633` (+0.141), trong khi `AP50 truck` giảm từ `0.078` xuống `0.033` (-0.045).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**:
  - Cải thiện nhiều nhất là `pedestrian` (+0.141 AP50 so với baseline, và phục hồi mạnh từ `0.331` ở `round0` lên `0.633` ở `round2`), vì ở `round0` chỉ có 3 box `pedestrian` nên model ban đầu bị tụt recall (`0.100`), sau đó được bổ sung thêm mẫu ở `round1` (2 box) và `round2` (5 box) giúp `recall` của lớp này tăng lên `0.600`.
  - Kém nhất là `truck` (`AP50 = 0.033`, `tp = 0`, `fp = 5`, `fn = 5` ở `round2`), do dữ liệu mất cân bằng nghiêm trọng: toàn bộ 50 ảnh train chỉ có 7 box `truck` (3 ở `round0`, 2 ở `round1`, 2 ở `round2`) và bộ test chỉ có 5 box `truck`, không đủ mẫu để model học đặc trưng phân biệt xe tải với ô tô cỡ lớn.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - Bỏ sót (FN): `d19_035.jpg` có 1 nhãn thật `car` (`(187, 150, 205, 166)`), nhưng trong `results/round2/test_predictions.csv` không có dự đoán nào (`conf >= 0.25`). Giả thuyết: chiếc xe ở rất xa với kích thước nhỏ (~18 × 16 px, sát ngưỡng tối thiểu 16 px) nên đặc trưng thị giác yếu và dễ bị mất khi đi qua backbone.
  - Nhận nhầm (FP): `d19_272.jpg` có 2 nhãn thật `truck` (`(166, 121, 222, 183)` và `(229, 152, 242, 168)`), nhưng model dự đoán thành `car` (ví dụ box `car` tại `(149.3, 116.8, 214.9, 192.4)` với `conf = 0.3829`) và không nhận ra `truck` nào. Giả thuyết: do thiếu mẫu `truck` trong tập train, model có thiên lệch dự đoán lớp đa số (`car`) cho các phương tiện có kích thước lớn.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**: 20 ảnh ở vòng 0 được chọn rải đều theo thời gian nên mật độ đối tượng thấp hơn (39 box / 20 ảnh ≈ 1.95 box/ảnh). Trong khi đó, các ảnh model chọn ở vòng 1 và vòng 2 qua Active Learning tập trung vào những khung hình có nhiều vật thể, xe ở xa hoặc bị che khuất/cắt ở mép ảnh (68 box / 15 ảnh ≈ 4.53 box/ảnh ở `round1` và 47 box / 15 ảnh ≈ 3.13 box/ảnh ở `round2`), giúp mỗi lượt gán nhãn tập trung đúng vào vùng model hay phân vân.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**: Số lượng ảnh và nhãn test rất nhỏ (30 ảnh, đặc biệt `truck` chỉ có 5 box và `pedestrian` có 10 box). Vì vậy, chỉ cần 1–2 box thay đổi kết quả khớp IoU là AP50 của lớp thiểu số và mAP50 biến động mạnh; các chỉ số này chỉ phản ánh xu hướng cải thiện trên 3 đoạn ghi (`R04`, `R05`, `R06`) chứ chưa đủ cơ sở khẳng định khả năng tổng quát trên nhiều điều kiện ánh sáng, thời tiết hay tuyến đường khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**: Tôi dừng ở vòng 2 (`round2`, tổng 50 ảnh train) vì đã hoàn thành đủ 2 vòng Active Learning theo yêu cầu bài lab, đồng thời độ bất định trên pool đã giảm rõ rệt (mức `uncertainty` cao nhất trong `results/round2/scores.csv` giảm xuống `0.5000` so với `0.9831` ở `round0` và `0.9220` ở `round1`, và số chỉnh sửa tay khi soát pre-label ở `round2` cũng giảm còn 2 thêm / 2 xóa, 0 chỉnh / 0 đổi lớp). Nếu có thêm 2 giờ, tôi sẽ: (1) bổ sung có chủ đích các khung hình chứa `truck` và `pedestrian` để khắc phục mất cân bằng lớp, (2) mở rộng bộ test độc lập từ nhiều đoạn ghi hơn để đánh giá ổn định hơn, và (3) thử nghiệm tinh chỉnh cấu hình huấn luyện (như mở khóa thêm tầng `freeze` hoặc tăng `imgsz`) cho vòng 3.
