# app_streamlit.py  —  GUI tiếng Việt + mô tả + hiển thị ảnh minh hoạ
# ---------------------------------------------------------------
# Cách chạy:
#   python -m venv .venv
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   .\.venv\Scripts\Activate.ps1
#   python train_pipeline.py
#   python -m streamlit run app_streamlit.py

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# ============== CẤU HÌNH CƠ BẢN ==============
st.set_page_config(page_title="Phân loại Nấm", page_icon="🍄", layout="wide")

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"
DATA_PATH  = APP_DIR / "mushrooms.csv"
ASSETS_DIR = APP_DIR / "assets"    # nơi đặt ảnh minh hoạ

st.title("🍄 Dự đoán Nấm: Ăn được hay Độc")

# ============== BẢN DỊCH TIẾNG VIỆT (hiển thị trong UI) ==============
VN = {
    "cap-shape": {
        "b":"Hình chuông (Loại A)","c":"Hình nón (Loại B)","x":"Lồi (Loại C)",
        "f":"Phẳng (Loại D)","k":"Có u (Loại E)","s":"Lõm (Loại F)"
    },
    "cap-surface": {
        "f":"Dạng sợi (A)","g":"Có rãnh (B)","y":"Có vảy (C)","s":"Nhẵn (D)"
    },
    "cap-color": {
        "n":"Nâu","b":"Vàng nhạt","c":"Màu quế","g":"Xám","r":"Xanh lá","p":"Hồng",
        "u":"Tím","e":"Đỏ","w":"Trắng","y":"Vàng"
    },
    "bruises": {"t":"Có vết bầm","f":"Không có"},
    "odor": {
        "a":"Mùi hạnh nhân","l":"Mùi hồi","c":"Mùi nhựa gỗ",
        "y":"Mùi tanh cá","f":"Mùi thối","m":"Mùi ẩm mốc",
        "n":"Không mùi","p":"Mùi hăng","s":"Mùi cay"
    },
    "gill-attachment": {"a":"Gắn vào cuống","d":"Hạ xuống","f":"Tách rời","n":"Có khía"},
    "gill-spacing": {"c":"Khít","w":"Dày đặc","d":"Xa"},
    "gill-size": {"b":"Rộng","n":"Hẹp"},
    "gill-color": {
        "k":"Đen","n":"Nâu","b":"Vàng nhạt","h":"Nâu socola","g":"Xám","r":"Xanh",
        "o":"Cam","p":"Hồng","u":"Tím","e":"Đỏ","w":"Trắng","y":"Vàng"
    },
    "stalk-shape": {"e":"Phình to dần","t":"Thon dần"},
    "stalk-root": {
        "b":"Gốc phình củ","c":"Dạng chùy","u":"Dạng chén","e":"Đều",
        "z":"Sợi rễ","r":"Có rễ","?":"(Thiếu dữ liệu)"
    },
    "stalk-surface-above-ring": {"f":"Sợi","y":"Vảy","k":"Lụa","s":"Nhẵn"},
    "stalk-surface-below-ring": {"f":"Sợi","y":"Vảy","k":"Lụa","s":"Nhẵn"},
    "stalk-color-above-ring": {
        "n":"Nâu","b":"Vàng nhạt","c":"Màu quế","g":"Xám","o":"Cam","p":"Hồng",
        "e":"Đỏ","w":"Trắng","y":"Vàng"
    },
    "stalk-color-below-ring": {
        "n":"Nâu","b":"Vàng nhạt","c":"Màu quế","g":"Xám","o":"Cam","p":"Hồng",
        "e":"Đỏ","w":"Trắng","y":"Vàng"
    },
    "veil-type": {"p":"Màng một phần","u":"Màng bao trùm"},
    "veil-color": {"n":"Nâu","o":"Cam","w":"Trắng","y":"Vàng"},
    "ring-number": {"n":"Không vòng","o":"1 vòng","t":"2 vòng"},
    "ring-type": {
        "c":"Màng nhện","e":"Tan biến","f":"Xoè","l":"Lớn","n":"Không có",
        "p":"Buông","s":"Bọc","z":"Vùng"
    },
    "spore-print-color": {
        "k":"Đen","n":"Nâu","b":"Vàng nhạt","h":"Nâu socola","r":"Xanh",
        "o":"Cam","u":"Tím","w":"Trắng","y":"Vàng"
    },
    "population": {
        "a":"Phong phú","c":"Từng cụm","n":"Nhiều","s":"Rải rác","v":"Một vài","y":"Đơn độc"
    },
    "habitat": {
        "g":"Bãi cỏ","l":"Lá rụng","m":"Đồng cỏ","p":"Lối mòn","u":"Đô thị",
        "w":"Bỏ hoang","d":"Rừng"
    }
}

# (Không bắt buộc) mapping mô tả ngắn ban đầu của bạn — nếu cần dùng ở chỗ khác
features = {
    "cap-shape": {
        "b": "Mũ chuông (bell)","c": "Mũ nón (conical)","x": "Mũ lồi (convex)",
        "f": "Mũ phẳng (flat)","k": "Mũ núm (knobbed)","s": "Mũ lõm (sunken)"
    },
    "cap-surface": {
        "f": "Bề mặt sợi (fibrous)","g": "Có rãnh (grooves)","y": "Vảy (scaly)","s": "Nhẵn (smooth)"
    },
    "cap-color": {
        "n": "Nâu (brown)","b": "Vàng nhạt (buff)","c": "Quế (cinnamon)","g": "Xám (gray)",
        "r": "Xanh lá (green)","p": "Hồng (pink)","u": "Tím (purple)","e": "Đỏ (red)",
        "w": "Trắng (white)","y": "Vàng (yellow)"
    },
    "odor": {
        "a": "Mùi hạnh nhân (almond)","l": "Mùi hồi (anise)","c": "Mùi nhựa than (creosote)",
        "y": "Mùi tanh cá (fishy)","f": "Mùi thối (foul)","m": "Mùi mốc (musty)",
        "n": "Không mùi (none)","p": "Mùi hăng (pungent)","s": "Mùi cay (spicy)"
    },
    "gill-color": {
        "k": "Đen (black)","n": "Nâu (brown)","b": "Vàng nhạt (buff)","h": "Chocolate",
        "g": "Xám (gray)","r": "Xanh lá (green)","o": "Cam (orange)","p": "Hồng (pink)",
        "u": "Tím (purple)","e": "Đỏ (red)","w": "Trắng (white)","y": "Vàng (yellow)"
    },
    "spore-print-color": {
        "k": "Đen (black)","n": "Nâu (brown)","b": "Vàng nhạt (buff)","h": "Chocolate",
        "r": "Xanh lá (green)","o": "Cam (orange)","u": "Tím (purple)","w": "Trắng (white)",
        "y": "Vàng (yellow)"
    },
}

# ============== ẢNH MINH HOẠ: chỉ hiển thị cho các lựa chọn bạn yêu cầu ==============
IMG_MAP = {
    ("cap-shape", "b"): "cap-shape_b.jpg",                  # mũ hình chuông
    ("cap-shape", "c"): "cap-shape_c.jpg",                  # mũ hình nón
    ("cap-surface", "f"): "cap-surface_f.jpg",              # bề mặt dạng sợi
    ("cap-color", "n"): "cap-color_n.jpg",                  # mũ màu nâu
    ("gill-color", "k"): "gill-color_k.jpg",                # gills màu đen
    ("spore-print-color", "w"): "spore-print-color_w.jpg",  # bào tử trắng
}

# ============== TIỆN ÍCH HIỂN THỊ ==============
def options_for(feature: str, values):
    """Hiển thị 'Nhãn tiếng Việt (mã gốc)' trong selectbox."""
    m = VN.get(feature, {})
    opts = []
    for v in sorted(values):
        label = m.get(v, v)
        opts.append(f"{label} ({v})")
    return opts

def decode_choice(display_text: str):
    """Từ '… (x)' lấy lại mã 'x'."""
    if "(" in display_text and display_text.endswith(")"):
        return display_text.split("(")[-1][:-1]
    return display_text

def show_images_for_choices(choices: dict):
    """Hiển thị ảnh minh hoạ nếu có trong ./assets/ theo lựa chọn hiện tại."""
    shown = False
    for (feat, code), fname in IMG_MAP.items():
        if choices.get(feat) == code:
            p = ASSETS_DIR / fname
            if p.exists():
                caption = f"{feat}: {VN.get(feat, {}).get(code, code)}"
                st.image(str(p), caption=caption, use_column_width=True)
                shown = True
    if not shown:
        st.info("Chưa có ảnh phù hợp với lựa chọn hiện tại. "
                "Hãy thêm ảnh vào thư mục `assets/` theo đúng tên file đã cấu hình.")

# ============== ĐỌC DỮ LIỆU & MÔ HÌNH (tự train nếu thiếu) ==============
@st.cache_data(show_spinner=False)
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    # nếu chưa có file cục bộ, tải nhanh từ mirror
    url = "https://raw.githubusercontent.com/epfml/ML_course/master/labs/ex11/mushrooms.csv"
    df = pd.read_csv(url)
    df.to_csv(DATA_PATH, index=False)
    return df

@st.cache_resource(show_spinner=True)
def get_or_train_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)["pipeline"]
    st.info("Không thấy model.pkl → đang huấn luyện nhanh (OHE + RandomForest)…")
    df = load_data()
    y = df["class"]
    X = df.drop(columns=["class"])
    cat_cols = X.columns.tolist()
    prep = ColumnTransformer([("ohe", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
                             remainder="drop")
    pipe = Pipeline([("prep", prep),
                     ("clf", RandomForestClassifier(n_estimators=300, random_state=42))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    pipe.fit(Xtr, ytr)
    acc = pipe.score(Xte, yte)
    joblib.dump({"pipeline": pipe, "columns": cat_cols}, MODEL_PATH)
    st.success(f"Huấn luyện xong. Accuracy test ≈ {acc:.4f}")
    return pipe

pipe = get_or_train_model()
raw = load_data()

# Thứ tự cột trong form (khớp dữ liệu)
FEATURES = [
    "cap-shape","cap-surface","cap-color","bruises","odor",
    "gill-attachment","gill-spacing","gill-size","gill-color",
    "stalk-shape","stalk-root",
    "stalk-surface-above-ring","stalk-surface-below-ring",
    "stalk-color-above-ring","stalk-color-below-ring",
    "veil-type","veil-color","ring-number","ring-type",
    "spore-print-color","population","habitat",
]

# ============== FORM LỰA CHỌN ==============
st.markdown("### 🔎 Nhập đặc trưng hình thái ")
feature_values = {c: sorted(raw[c].unique().tolist()) for c in FEATURES}

with st.form("form-vn"):
    cols = st.columns(3)
    choices = {}
    for i, feat in enumerate(FEATURES):
        with cols[i % 3]:
            label = feat.replace("-", " ").title()
            opts = options_for(feat, feature_values[feat])
            sel = st.selectbox(label, opts, index=0, key=f"sel_{feat}")
            choices[feat] = decode_choice(sel)
    submitted = st.form_submit_button("Dự đoán")

# ============== ẢNH MINH HOẠ ==============
with st.expander("🖼️ Ảnh minh hoạ (tự hiển thị theo lựa chọn)"):
    show_images_for_choices(choices)

# ============== DỰ ĐOÁN ==============
if submitted:
    X_infer = pd.DataFrame([choices])  # giữ mã gốc để khớp OHE
    pred = pipe.predict(X_infer)[0]
    proba = getattr(pipe, "predict_proba", lambda x: [[None, None]])(X_infer)[0]

    label = "ĂN ĐƯỢC (e)" if pred == "e" else "ĐỘC (p)"
    color = "#10B981" if pred == "e" else "#EF4444"
    st.markdown(f"## ✅ Kết quả: <span style='color:{color}'>{label}</span>", unsafe_allow_html=True)
    if proba[0] is not None:
        st.write(f"**Xác suất (e, p):** {proba}")

    # Bảng tóm tắt lựa chọn (dịch VN + mã)
    pretty = {k: VN.get(k, {}).get(v, v) + f" ({v})" for k, v in choices.items()}
    st.write("### 🧾 Đặc trưng đã chọn")
    st.dataframe(pd.DataFrame([pretty]).T.rename(columns={0: "Giá trị"}))

st.caption("Giao diện tiếng Việt. Dữ liệu: UCI Mushroom. Mô hình: OHE + RandomForest. "
           "Lưu ý: Dự đoán chỉ mang tính tham khảo, không dùng để ăn thử nấm ngoài thực tế.")
