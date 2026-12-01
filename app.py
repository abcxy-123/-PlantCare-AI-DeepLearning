"""PlantCare AI — giao diện tiếng Việt cho mô hình phân loại lá cây PlantVillage.

"""
from pathlib import Path
import re

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch

from src.gradcam import make_gradcam
from src.utils import load_checkpoint, predict_image


# Các tên cây được dùng trong bản PlantVillage 15 lớp.
TEN_CAY = {
    "tomato": "Cà chua",
    "potato": "Khoai tây",
    "pepper, bell": "Ớt chuông",
    "pepper bell": "Ớt chuông",
    "pepper,bell": "Ớt chuông",
}

# Đối chiếu theo tên tình trạng sau dấu ___ của PlantVillage.
# Giữ riêng nhãn của từng loại cây trong checkpoint để dự đoán chính xác.
TEN_BENH = {
    "healthy": "Lá khỏe mạnh",
    "bacterial spot": "Bệnh đốm vi khuẩn",
    "early blight": "Bệnh cháy lá sớm",
    "late blight": "Bệnh mốc sương (cháy lá muộn)",
    "leaf mold": "Bệnh mốc lá",
    "septoria leaf spot": "Bệnh đốm lá Septoria",
    "spider mites two spotted spider mite": "Nhện đỏ hai chấm",
    "target spot": "Bệnh đốm đích",
    "tomato yellow leaf curl virus": "Bệnh xoăn vàng lá do vi-rút",
    "tomato mosaic virus": "Bệnh khảm lá do vi-rút",
}

TEN_MO_HINH = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0",
}


def chuan_hoa(ten):
    """Chuẩn hóa chữ và dấu phân cách, không thay đổi nhãn dùng để suy luận."""
    return re.sub(r"\s+", " ", ten.replace("_", " ").replace("-", " ").strip()).casefold()


def dich_nhan(nhan_goc):
    """Đổi tên lớp gốc sang tên tiếng Việt chỉ để hiển thị."""
    cay, vach, benh = nhan_goc.partition("___")
    if not vach:
        return "Không xác định", nhan_goc.replace("_", " ")
    ten_cay = TEN_CAY.get(chuan_hoa(cay), cay.replace("_", " "))
    ten_benh = TEN_BENH.get(chuan_hoa(benh), benh.replace("_", " "))
    return ten_cay, ten_benh


def ten_mo_hinh(duong_dan):
    ten = Path(duong_dan).stem.removesuffix("_best")
    return TEN_MO_HINH.get(ten, ten)


st.set_page_config(page_title="PlantCare AI | Nhận diện bệnh lá cây", page_icon="🌿", layout="wide")
st.title("🌿 PlantCare AI – Nhận diện bệnh trên lá cây")
st.caption("Ứng dụng trí tuệ nhân tạo hỗ trợ phân loại tình trạng lá cà chua, khoai tây và ớt chuông")

files = sorted(Path("checkpoints").glob("*_best.pt"))
if not files:
    st.warning("Chưa tìm thấy mô hình đã huấn luyện. Hãy chép các tệp .pt vào thư mục checkpoints của dự án.")
    st.info("Bạn không cần huấn luyện lại nếu đã tải mô hình từ Google Colab về máy.")
    st.stop()

selected = st.selectbox(
    "Chọn mô hình trí tuệ nhân tạo",
    files,
    format_func=ten_mo_hinh,
)


@st.cache_resource(show_spinner="Đang nạp mô hình trí tuệ nhân tạo...")
def tai_mo_hinh(duong_dan):
    thiet_bi = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mo_hinh, thong_tin = load_checkpoint(str(duong_dan), thiet_bi)
    return mo_hinh, thong_tin, thiet_bi


try:
    model, meta, device = tai_mo_hinh(selected)
except Exception as loi:
    st.error("Không thể tải mô hình. Hãy kiểm tra tệp trong thư mục checkpoints.")
    st.exception(loi)
    st.stop()

st.info(
    f"**Mô hình:** {TEN_MO_HINH.get(meta['model_name'], meta['model_name'])}  |  "
    f"**Số lớp phân loại:** {len(meta['labels'])}  |  "
    f"**Thiết bị xử lý:** {'Card đồ họa (GPU)' if device.type == 'cuda' else 'Bộ xử lý (CPU)'}"
)

uploaded = st.file_uploader("Tải ảnh lá cây từ máy tính (JPG, JPEG hoặc PNG)", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.caption("Chọn một ảnh rõ nét có lá cà chua, khoai tây hoặc ớt chuông để bắt đầu phân tích.")
else:
    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Không đọc được ảnh. Vui lòng chọn một ảnh JPG hoặc PNG hợp lệ.")
        st.stop()

    left, right = st.columns(2, gap="large")
    left.image(image, caption="Ảnh lá cây bạn đã tải lên", use_container_width=True)

    with st.spinner("Trí tuệ nhân tạo đang phân tích ảnh lá cây..."):
        predictions = predict_image(model, image, meta["labels"], device)

    nhan_tot_nhat, diem_cao_nhat = predictions[0]
    ten_cay, ten_benh = dich_nhan(nhan_tot_nhat)

    with right:
        st.subheader("Kết quả nhận diện")
        st.write(f"**Loại cây:** {ten_cay}")
        st.write(f"**Tình trạng lá:** {ten_benh}")
        st.metric("Điểm dự đoán của mô hình", f"{diem_cao_nhat * 100:.1f}%")

        st.write("**Ba kết quả có điểm cao nhất**")
        bang = pd.DataFrame(
            [
                {
                    "Loại cây": dich_nhan(nhan)[0],
                    "Tình trạng / bệnh": dich_nhan(nhan)[1],
                    "Điểm dự đoán (%)": round(diem * 100, 2),
                }
                for nhan, diem in predictions
            ]
        )
        st.dataframe(bang, use_container_width=True, hide_index=True)

        if st.checkbox("Hiển thị bản đồ vùng ảnh mà mô hình chú ý", value=True):
            try:
                right.image(
                    make_gradcam(model, image, device),
                    caption="Bản đồ chú ý Grad-CAM (không phải vùng bệnh được xác định chính xác)",
                    use_container_width=True,
                )
            except Exception:
                st.warning("Không thể tạo bản đồ chú ý cho ảnh này; kết quả dự đoán vẫn sử dụng được.")

    st.warning(
        
        "Lưu ý: Kết quả dự đoán chỉ mang tính chất tham khảo. "
        "Để xác định chính xác tình trạng lá cây, hãy tham khảo ý kiến chuyên gia nông nghiệp."
    )
