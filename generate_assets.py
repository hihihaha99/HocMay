import os
from PIL import Image, ImageDraw, ImageFont

# Thư mục lưu ảnh
os.makedirs("assets", exist_ok=True)

# Mapping mô tả ngắn (có thể bổ sung thêm)
features = {
    "cap-shape": {
        "b":"Mũ chuông (b)",
        "c":"Mũ nón (c)",
        "x":"Mũ lồi (x)"
    },
    "cap-surface": {
        "f":"Bề mặt sợi (f)",
        "g":"Có rãnh (g)",
        "s":"Nhẵn (s)"
    },
    "cap-color": {
        "n":"Nâu (n)",
        "b":"Vàng nhạt (b)",
        "w":"Trắng (w)"
    },
    "odor": {
        "a":"Mùi hạnh nhân (a)",
        "f":"Mùi thối (f)",
        "n":"Không mùi (n)"
    },
    "gill-color": {
        "k":"Đen (k)",
        "w":"Trắng (w)",
        "y":"Vàng (y)"
    },
    "spore-print-color": {
        "k":"Đen (k)",
        "w":"Trắng (w)",
        "n":"Nâu (n)"
    },
}

# Hàm vẽ ảnh placeholder
def make_image(text, filename):
    img = Image.new("RGB", (400, 300), color=(240, 240, 240))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    d.text((10, 140), text, fill=(0, 0, 0), font=font)
    img.save(filename)

# Sinh ảnh cho từng loại
for feat, vals in features.items():
    for code, desc in vals.items():
        fname = f"assets/{feat}_{code}.jpg"
        make_image(desc, fname)

print("✅ Đã tạo bộ ảnh placeholder trong thư mục assets/")
