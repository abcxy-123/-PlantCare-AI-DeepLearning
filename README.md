# 🌿 PlantCare AI — Nhận diện bệnh trên lá cây bằng Deep Learning

<p align="center">
  <strong>Phân loại bệnh và trạng thái khỏe mạnh của lá cây trên bộ dữ liệu PlantVillage</strong><br>
  <em>Python · PyTorch · MobileNetV3-Small · EfficientNet-B0 · Streamlit · Grad-CAM</em>
</p>

> **Đồ án học phần Deep Learning** — Đây là dự án phân loại **ảnh lá cây**, không phải phần mềm chẩn đoán bệnh cây đã được kiểm định ngoài thực địa.

## 📌 Giới thiệu

**PlantCare AI** là ứng dụng hỗ trợ nhận biết tình trạng lá cây qua hình ảnh. Nhóm thực hiện huấn luyện, fine-tune và so sánh hai kiến trúc mạng nơ-ron tích chập (CNN): **MobileNetV3-Small** và **EfficientNet-B0**. Mô hình đã huấn luyện được nạp vào giao diện web **Streamlit** để người dùng tải ảnh JPG/PNG và xem kết quả dự đoán bằng tiếng Việt.

Các chức năng hiện có:

- Phân loại ảnh lá của **cà chua, khoai tây và ớt chuông** trong phạm vi **15 lớp** thuộc PlantVillage.
- Chọn giữa hai mô hình CNN đã huấn luyện; hiển thị **3 nhãn có điểm dự đoán cao nhất**.
- Hiển thị tên cây, tình trạng/bệnh và điểm dự đoán bằng **tiếng Việt**.
- Hiển thị **Grad-CAM** để tham khảo vùng ảnh có đóng góp vào quyết định mô hình.
- Đánh giá bằng **Accuracy, Macro Precision, Macro Recall, Macro F1**, confusion matrix và biểu đồ quá trình học.

## 🖼️ Giao diện chạy thực tế

![Giao diện PlantCare AI nhận diện lá cà chua trên Streamlit](docs/images/plantcare-demo.png)

*Ảnh chụp từ lần chạy website thực tế của nhóm. Với ảnh minh họa, website dự đoán “Tomato – Septoria leaf spot” khoảng 71,5%. Đây là điểm đầu ra của mô hình, **không phải kết luận chuyên môn**. Ảnh được chụp trước khi cập nhật toàn bộ nhãn hiển thị sang tiếng Việt.*

## 🧠 Kiến trúc hệ thống

```mermaid
flowchart TD
    A[PlantVillage: ảnh lá và nhãn] --> B[Tiền xử lý và chia dữ liệu]
    B --> C[MobileNetV3-Small]
    B --> D[EfficientNet-B0]
    C --> E[Huấn luyện và đánh giá]
    D --> E
    E --> F[Checkpoint .pt]
    F --> G[Ứng dụng Streamlit]
    H[Người dùng tải ảnh JPG / PNG] --> G
    G --> I[Top-3 dự đoán và Grad-CAM]
```

**Phân biệt hai phần:** Google Colab được dùng để **huấn luyện/đánh giá**; website trên Windows **chỉ nạp checkpoint `.pt` để suy luận**. Khi chạy website không cần huấn luyện lại và không cần giữ Colab mở.

## 📊 Bộ dữ liệu và cấu hình thực nghiệm

- **Nguồn:** [PlantVillage trên Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage), tham khảo [repository PlantVillage của tác giả](https://github.com/spMohanty/PlantVillage-Dataset).
- **Phạm vi đã chạy:** 3 cây (Tomato, Potato, Pepper), **15 lớp** (kết hợp cây và tình trạng bệnh/khỏe mạnh).
- **Tổng số ảnh được chọn:** **22.787**.
- **Tập train chính thức sau lọc:** 18.291 ảnh; được tách tiếp thành **train 14.612** và **validation 3.679**.
- **Tập test độc lập:** **4.496** ảnh.
- **Đầu vào:** ảnh RGB, kích thước **224 × 224**; chuẩn hóa theo ImageNet; tăng cường dữ liệu khi huấn luyện (lật, xoay, thay đổi màu nhẹ).
- **Phương pháp:** Transfer Learning với trọng số pretrained; **2 epoch** huấn luyện classifier, sau đó **3 epoch** fine-tuning các khối đặc trưng cuối; batch size **32**, seed **42**.
- **Môi trường huấn luyện đã sử dụng:** Google Colab, **GPU Tesla T4**.

> Tập train/test tuân theo danh sách của bộ dữ liệu; validation được tách từ train với cơ chế nhóm lá (`leaf_id`) trong mã nguồn để giảm rò rỉ dữ liệu. Không đưa test vào quá trình tối ưu tham số.

## 📈 Kết quả thực nghiệm trên tập test

Số liệu dưới đây lấy từ lần chạy hai mô hình trên **4.496 ảnh test** trong Colab:

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Thời gian model/ảnh* |
|:--|--:|--:|--:|--:|--:|
| **MobileNetV3-Small** | 97,26% | 96,87% | 96,92% | 96,84% | **0,727 ms** |
| **EfficientNet-B0** | **98,71%** | **98,45%** | **98,57%** | **98,50%** | 1,293 ms |

\* *Thời gian này chỉ là phần suy luận của mô hình trong phép đo đã chạy, không bao gồm toàn bộ thời gian tải ảnh, tiền xử lý và render giao diện; không phải benchmark tổng thể của website.*

**Nhận xét:** EfficientNet-B0 có Accuracy và Macro F1 cao hơn trên PlantVillage nên được chọn làm mô hình ưu tiên cho demo; MobileNetV3-Small có thời gian suy luận thấp hơn trong phép đo này. Cả hai vẫn có thể nhầm lẫn khi gặp ảnh thực địa khác điều kiện chụp của PlantVillage.

## 🗂️ Cấu trúc dự án

```text
PlantCare_AI_Project/
├── app.py                       # Website Streamlit (giao diện tiếng Việt)
├── requirements.txt             # Các thư viện Python
├── README.md                    # Giới thiệu và hướng dẫn dự án
├── notebooks/
│   └── PlantCare_AI_Colab.ipynb # Notebook huấn luyện trên Google Colab
├── src/
│   ├── prepare_data.py          # Tải/lọc dữ liệu PlantVillage
│   ├── data.py                  # Dataset, DataLoader và tiền xử lý
│   ├── models.py                # Tạo kiến trúc CNN
│   ├── train.py                 # Huấn luyện và lưu checkpoint
│   ├── evaluate.py              # Đánh giá tập test
│   ├── compare.py               # So sánh hai mô hình
│   ├── predict.py               # Dự đoán ảnh bằng dòng lệnh
│   ├── utils.py                 # Tải checkpoint, hàm hỗ trợ
│   └── gradcam.py               # Trực quan hóa Grad-CAM
├── scripts/
│   └── make_toy_data.py         # Tạo ảnh giả chỉ để kiểm thử code
├── docs/images/
│   └── plantcare-demo.png       # Ảnh chụp demo website
├── checkpoints/                # Đặt file .pt ở đây (không commit lên Git)
├── data/                       # Dữ liệu lớn (không commit lên Git)
└── results/                    # Kết quả thí nghiệm được tạo khi chạy
```

## 🚀 Chạy website trên Windows bằng VS Code

**Yêu cầu:** Python (đã kiểm tra với **3.12.7**), Git, kết nối mạng để cài thư viện lần đầu; đã có file checkpoint `.pt` tải từ Colab.

**1. Lấy mã nguồn:**

```powershell
# Clone một lần nếu máy chưa có dự án
git clone https://github.com/abcxy-123/-PlantCare-AI-DeepLearning.git
cd ".\-PlantCare-AI-DeepLearning"
```

*Nếu dự án đã ở `D:\hoc sau\PlantCare_AI_Project`, chỉ cần mở thư mục đó bằng VS Code, không cần clone lại.*

**2. (Khuyến nghị) Tạo môi trường Python riêng, cài thư viện:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Chép các file checkpoint từ Colab** vào thư mục `checkpoints/`:

```text
checkpoints/
├── mobilenet_v3_small_best.pt
└── efficientnet_b0_best.pt
```

> GitHub không chứa sẵn hai file `.pt`. Nếu chưa có, lấy từ tệp ZIP kết quả huấn luyện trên máy cá nhân hoặc xuất lại từ Google Colab. **Không cần tải lại dữ liệu 2 GB để chỉ chạy website.**

**4. Chạy website trong Terminal của VS Code:**

```powershell
# Khi dùng Python đã cài toàn hệ thống:
python -m streamlit run app.py

# Hoặc khi dùng môi trường .venv ở bước 2:
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở [http://localhost:8501](http://localhost:8501). Giữ Terminal chạy khi dùng website; nhấn `Ctrl + C` để dừng.

**5. Kiểm tra:** chọn **EfficientNet-B0**, tải ảnh `.jpg`/`.png` của cây thuộc phạm vi huấn luyện, xem tên bệnh tiếng Việt, ba dự đoán và Grad-CAM. Ảnh quá khác dữ liệu huấn luyện có thể dự đoán sai.

## 🧪 Huấn luyện lại trên Google Colab (tùy chọn)

Mở `notebooks/PlantCare_AI_Colab.ipynb` bằng [Google Colab](https://colab.research.google.com/), bật GPU nếu có, sau đó chạy các ô theo thứ tự. Notebook hỗ trợ tải ZIP mã nguồn, cài thư viện, chuẩn bị PlantVillage, huấn luyện, đánh giá, thử ảnh riêng và xuất checkpoint.

Có thể chạy các lệnh sau trong terminal tại thư mục gốc dự án (chỉ khi đã chuẩn bị môi trường và dữ liệu):

```powershell
python -m src.prepare_data --crops Tomato,Potato,Pepper
python -m src.train --model mobilenet_v3_small --head-epochs 2 --finetune-epochs 3 --batch-size 32 --workers 2
python -m src.train --model efficientnet_b0 --head-epochs 2 --finetune-epochs 3 --batch-size 32 --workers 2
python -m src.evaluate --checkpoint checkpoints/mobilenet_v3_small_best.pt --batch-size 32 --workers 2
python -m src.evaluate --checkpoint checkpoints/efficientnet_b0_best.pt --batch-size 32 --workers 2
python -m src.compare
```

**Lưu ý:** dữ liệu gốc tải về khoảng 2,18 GB trước giải nén. Những lệnh trên sẽ huấn luyện **mô hình mới**, kết quả có thể khác lần thực nghiệm đã trình bày. Tải checkpoint ra khỏi bộ nhớ tạm của Colab trước khi ngắt phiên.

## ⚠️ Giới hạn

- Accuracy 98,71% là kết quả **tập test PlantVillage**, không phải cam kết khi chụp lá ngoài đồng ruộng.
- Điểm softmax chưa được hiệu chuẩn để dùng như xác suất chẩn đoán chính xác.
- Grad-CAM là bản đồ giải thích vùng mô hình chú ý, **không phải vùng bệnh được khoanh chính xác**.
- Dự án hiện chỉ hỗ trợ những lớp đã học. **Không dùng kết quả đơn lẻ để quyết định thuốc hoặc cách xử lý cây trồng.**
- Ảnh do AI tạo để thử giao diện **không dùng làm bằng chứng độ chính xác khoa học**.

## 📚 Tài liệu tham khảo

1. [PlantVillage — Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage)
2. [PlantVillage-Dataset — GitHub tác giả](https://github.com/spMohanty/PlantVillage-Dataset)
3. Mohanty, S. P., Hughes, D. P. & Salathé, M. (2016). [*Using Deep Learning for Image-Based Plant Disease Detection*](https://doi.org/10.3389/fpls.2016.01419). *Frontiers in Plant Science*.
4. [PyTorch](https://pytorch.org/) · [Torchvision](https://pytorch.org/vision/) · [Streamlit](https://streamlit.io/)

---

**PlantCare AI** — Đồ án học sâu | Mã nguồn phục vụ học tập và thực nghiệm.
