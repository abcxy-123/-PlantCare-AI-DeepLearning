# MẪU NỘI DUNG BÁO CÁO THỰC NGHIỆM — PLANTCARE AI

**Lưu ý:** Điền bằng kết quả đo thật từ thư mục `results/`; không tự đặt số liệu.

## 1. Giới thiệu
Đề tài giải quyết bài toán phân loại ảnh lá cây nhằm nhận biết cây khỏe mạnh hoặc một nhóm bệnh đã có trong PlantVillage. Đầu vào là ảnh một chiếc lá, đầu ra là nhãn kết hợp loại cây–tình trạng bệnh và điểm số dự đoán của mô hình. Đây không phải bài toán xác định vị trí bệnh trên ảnh bằng bounding box.

## 2. Dữ liệu và tiền xử lý
- Nguồn: PlantVillage của Mohanty và cộng sự.
- Phạm vi chạy: [15 lớp/38 lớp — đánh dấu theo phần đã thực hiện].
- Train/test: sử dụng manifest chính thức được phát hành cùng bộ dữ liệu.
- Validation: tách theo nhóm leaf_id từ train để giảm nguy cơ rò rỉ dữ liệu.
- Resize ảnh về 224×224; chuẩn hóa ImageNet; áp dụng lật, xoay và điều chỉnh nhẹ độ sáng/màu trên train.

## 3. Kiến trúc và thiết lập huấn luyện
- MobileNetV3-Small: backbone CNN tối ưu gọn nhẹ.
- EfficientNet-B0: backbone CNN cân bằng số tham số và độ chính xác.
- Khởi tạo ImageNet pretrained, thay classifier cuối theo số lớp.
- Giai đoạn 1: chỉ huấn luyện classifier.
- Giai đoạn 2: fine-tune ba block đặc trưng cuối.
- Seed: 42, Loss: CrossEntropyLoss, Optimizer: AdamW.
- Epochs, batch size, learning rates: [điền theo lệnh chạy].
- GPU, thư viện, thời gian: [điền cấu hình thật].

## 4. Kết quả test (điền từ `results/model_comparison.csv`)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Thời gian model/ảnh (giây) |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | [chưa chạy] | [chưa chạy] | [chưa chạy] | [chưa chạy] | [chưa chạy] |
| EfficientNet-B0 | [chưa chạy] | [chưa chạy] | [chưa chạy] | [chưa chạy] | [chưa chạy] |

**Ảnh cần chèn khi có kết quả:**
- `results/mobilenet_v3_small_learning_curve.png`
- `results/efficientnet_b0_learning_curve.png`
- `results/mobilenet_v3_small_confusion_matrix.png`
- `results/efficientnet_b0_confusion_matrix.png`

## 5. Phân tích lỗi
- Dựa trên file `*_per_class.csv`, chọn các lớp có F1 thấp nhất.
- Quan sát ảnh phân loại sai, nêu giả thuyết về triệu chứng giống nhau, ánh sáng, nền ảnh, mờ hoặc mất cân bằng lớp.
- Kiểm tra Grad-CAM để mô tả vùng mô hình chú ý; lưu ý Grad-CAM **không phải phân đoạn tổn thương**.
- Nếu có ảnh ngoài ruộng có nhãn đáng tin cậy, đánh giá riêng để kiểm tra domain shift. Không trộn ảnh này vào test PlantVillage.

## 6. Kết luận
- Trả lời mô hình nào tốt hơn theo Macro F1; đối chiếu tốc độ và kích thước mô hình.
- Trình bày hạn chế về điều kiện chụp của PlantVillage, nguy cơ phân loại nhầm và xác suất softmax chưa hiệu chuẩn.
- Đề xuất hướng cải thiện: thu thập dữ liệu ảnh thực địa, hiệu chuẩn xác suất, phân tích mất cân bằng lớp, triển khai mô hình gọn trên thiết bị di động.

## Tài liệu tham khảo
1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science. https://doi.org/10.3389/fpls.2016.01419
2. Repository PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
3. Hugging Face PlantVillage: https://huggingface.co/datasets/mohanty/PlantVillage
