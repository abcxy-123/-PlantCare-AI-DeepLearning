# 🌿 PlantCare AI — Đồ án Deep Learning PlantVillage

**Mục tiêu:** Nhận diện loại cây và tình trạng bệnh/khỏe mạnh từ ảnh lá; thực nghiệm so sánh **MobileNetV3-Small** và **EfficientNet-B0** dùng Transfer Learning, đánh giá chỉ số định lượng và demo Streamlit với Grad-CAM.

**Trạng thái:** Đây là **mã nguồn hoàn chỉnh để huấn luyện/đánh giá**, **chưa phải mô hình đã huấn luyện**. Kết quả thật sẽ được tạo sau khi bạn chạy các lệnh huấn luyện với PlantVillage. Không có accuracy giả định.

## A. Hướng dễ nhất — Google Colab (khuyến nghị)

1. Tải file ZIP dự án. Mở <https://colab.research.google.com/> và chọn `Upload notebook` → file `notebooks/PlantCare_AI_Colab.ipynb` đã giải nén.
2. `Runtime` → `Change runtime type` → chọn GPU (nếu có).
3. Chạy từng cell từ trên xuống. Cell đầu yêu cầu upload **tệp ZIP dự án** (`PlantCare_AI_Project.zip`).
4. Notebook chuẩn bị PlantVillage, huấn luyện 2 mô hình, kiểm thử và xuất kết quả. Sau khi xong tải các file `checkpoints/*.pt` hoặc toàn bộ kết quả để demo trên máy.

> Dữ liệu gốc `mohanty/PlantVillage` dùng archive `data.zip` khoảng **2.18 GB**, cần Internet và dung lượng ổ đĩa đủ (cache + ảnh giải nén). Lần chạy đầu tốn thời gian tải. Nếu Colab hết phiên, các file trên ổ tạm mất; cần chủ động lưu checkpoints vào Google Drive hoặc tải về.

## B. Chạy trên Windows PowerShell / Linux / macOS

Tại thư mục chứa README này:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

*Linux/macOS:* thay lệnh activate bằng `source .venv/bin/activate`.

**1. Tải và chuẩn bị dữ liệu chính thức** (3 cây, 15 lớp):

```powershell
python -m src.prepare_data --crops Tomato,Potato,Pepper
```

Hoặc để làm **38 lớp** (tất cả cây):

```powershell
python -m src.prepare_data --crops all
```

**2. Huấn luyện MobileNetV3:**

```powershell
python -m src.train --model mobilenet_v3_small --head-epochs 2 --finetune-epochs 5 --batch-size 32
```

**3. Huấn luyện EfficientNet-B0:**

```powershell
python -m src.train --model efficientnet_b0 --head-epochs 2 --finetune-epochs 5 --batch-size 32
```

Nếu GPU báo hết VRAM, đổi `--batch-size 16` hoặc `8`. CPU sẽ chạy chậm hơn nhiều. Mặc định thư viện tự tải trọng số ImageNet khi huấn luyện lần đầu.

**4. Đánh giá trên tập test (chỉ thực hiện sau khi huấn luyện):**

```powershell
python -m src.evaluate --checkpoint checkpoints/mobilenet_v3_small_best.pt
python -m src.evaluate --checkpoint checkpoints/efficientnet_b0_best.pt
python -m src.compare
```

Các file `results/` sẽ có: learning curves, confusion matrices, per-class F1, benchmark CSV, JSON chỉ số.

**5. Chạy website:**

```powershell
streamlit run app.py
```

Trang demo chỉ bắt đầu dự đoán khi bạn có checkpoint thật trong `checkpoints/`.

## C. Kiểm tra code offline mà KHÔNG tải dữ liệu lớn

Dành riêng cho kiểm tra lỗi kỹ thuật (KHÔNG sử dụng kết quả để báo cáo học thuật):

```powershell
python -m scripts.make_toy_data
python -m src.train --data-dir toy_data --model mobilenet_v3_small --head-epochs 1 --finetune-epochs 0 --batch-size 8 --workers 0 --no-pretrained
python -m src.evaluate --data-dir toy_data --checkpoint checkpoints/mobilenet_v3_small_best.pt --batch-size 8 --workers 0
```

Chạy xong kiểm tra xóa checkpoint và results của dữ liệu giả trước khi huấn luyện dữ liệu thật. Ảnh `toy_data/` là **ảnh tổng hợp để thử code**, không được coi là PlantVillage.

## D. Thiết kế thực nghiệm

- Ảnh RGB, chuẩn hóa ImageNet, resize `224×224`.
- Train/test dùng đúng danh sách chính thức `splits/color_train.txt` và `splits/color_test.txt` của tác giả; không tự trộn test vào train.
- Validation được tách **chỉ từ train**, theo `leaf_id`, bằng `StratifiedGroupKFold` (ngăn trùng nhóm lá giữa train/validation). Nhãn thuộc nhóm lá không xác định được tạm dùng fallback theo file; xem hạn chế bên dưới.
- Giống nhau giữa hai mô hình: tập dữ liệu, seed=42, số epoch và điều kiện thử nghiệm. Có 2 pha: train classifier rồi fine-tune ba block đặc trưng cuối.
- Chỉ số: test Accuracy, Macro Precision, Macro Recall, Macro F1, confusion matrix và tốc độ dự đoán phần model; theo dõi learning curves train/validation.
- Chọn checkpoint tốt nhất **dựa vào validation macro F1**; **test không được dùng để chọn tham số**.
- Grad-CAM chỉ giải thích vùng đóng góp cho dự đoán, không phải bản đồ phân đoạn bệnh.

**Hạn chế cần nói khi bảo vệ:** Bộ PlantVillage chủ yếu là ảnh nền được kiểm soát, độ chính xác trên test không đảm bảo chất lượng ngoài ruộng. Một số `leaf_id` có thể không khớp leaf-map và dùng ID fallback; official train/test split vẫn được giữ nguyên. Điểm softmax không phải độ tin cậy được hiệu chuẩn. Không khuyến nghị phun thuốc chỉ từ ảnh.

## E. Gợi ý nội dung báo cáo

1. Giới thiệu vấn đề, mục tiêu và phạm vi phân loại ảnh.
2. Tổng quan CNN, MobileNetV3, EfficientNet-B0, Transfer Learning, Grad-CAM.
3. PlantVillage, nhãn bệnh và quy trình chia dữ liệu tránh leakage.
4. Thiết lập thí nghiệm: ảnh 224, batch size, seed, epochs, learning rates, tài nguyên GPU.
5. Bảng chỉ số trên test, biểu đồ đường học, confusion matrix; phân tích những lớp bệnh hay nhầm.
6. Demo giao diện và kiểm thử một số ảnh tự chụp có nguồn/nhãn rõ ràng.
7. Kết luận, giới hạn, hướng mở rộng.

## F. Dữ liệu và trích dẫn

- [PlantVillage Dataset — Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage)
- [PlantVillage Repository — tác giả](https://github.com/spMohanty/PlantVillage-Dataset)
- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science. <https://doi.org/10.3389/fpls.2016.01419>

Bộ dữ liệu có điều khoản cấp phép riêng. Cần kiểm tra license khi tái phân phối hoặc triển khai thương mại. Không đính kèm dữ liệu 2 GB vào ZIP mã nguồn này.

## G. Dự đoán 1 ảnh trực tiếp trên dòng lệnh

```powershell
python -m src.predict --checkpoint checkpoints/mobilenet_v3_small_best.pt --image path/to/leaf.jpg
```

Không cần chạy website nếu chỉ muốn kiểm tra dự đoán từ terminal. Nhớ thay `path/to/leaf.jpg` bằng đường dẫn đến ảnh thật.
