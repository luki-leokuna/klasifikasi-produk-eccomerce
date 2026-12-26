import base64
import html
import io
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Produk E-Commerce",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "model_shopee_90plus_deploy.keras"
CLASSES_PATH = "class_names.json"

CATEGORY_META = {
    "Buku_Alat_Tulis": ("📚", "Buku & Alat Tulis"),
    "Elektronik_Gadget": ("📱", "Elektronik & Gadget"),
    "Jam_Tangan": ("⌚", "Jam Tangan"),
    "Kecantikan_Kesehatan": ("💄", "Kecantikan & Kesehatan"),
    "Makanan_Minuman": ("🍜", "Makanan & Minuman"),
    "Otomotif": ("🚗", "Otomotif"),
    "Pakaian": ("👕", "Pakaian"),
    "Sepatu": ("👟", "Sepatu"),
    "Tas": ("👜", "Tas"),
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-canvas: #f4f6fb;
    --bg-card: #ffffff;
    --bg-subtle: #f8fafc;
    --border-soft: #e5e9f2;
    --border-strong: #d5dceb;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --accent: #ee4d2d;
    --accent-hover: #d93f21;
    --accent-soft: #fff1ee;
    --accent-border: #fecfc4;
    --success: #059669;
    --success-soft: #ecfdf5;
    --warning: #d97706;
    --warning-soft: #fffbeb;
    --danger: #dc2626;
    --danger-soft: #fef2f2;
    --radius-lg: 18px;
    --radius-md: 12px;
    --shadow-card: 0 10px 30px -18px rgba(15, 23, 42, 0.22), 0 1px 3px rgba(15, 23, 42, 0.05);
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(900px 420px at 8% -6%, rgba(238, 77, 45, 0.09), transparent 60%),
        radial-gradient(760px 380px at 94% 0%, rgba(59, 130, 246, 0.08), transparent 58%),
        var(--bg-canvas);
}

/* Clean up Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
    height: 0.5rem;
}
[data-testid="stToolbar"] { display: none; }

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
}

/* Ensure crisp dark text on light canvas regardless of browser theme */
.stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3 {
    color: var(--text-primary);
}

/* Hero header */
.hero-wrap {
    text-align: center;
    padding: 0.4rem 0 1.8rem 0;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.36rem 0.9rem;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent) !important;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-bottom: 0.85rem;
}

.hero-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    display: inline-block;
}

.hero-title {
    font-size: clamp(1.75rem, 3.2vw, 2.4rem);
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.025em;
    color: var(--text-primary) !important;
    margin: 0 0 0.55rem 0;
}

.hero-title span {
    background: linear-gradient(120deg, #ee4d2d 0%, #ff7a45 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    max-width: 610px;
    margin: 0 auto;
    font-size: 0.98rem;
    line-height: 1.55;
    color: var(--text-secondary) !important;
    font-weight: 400;
}

/* Card containers (native Streamlit bordered containers) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-card);
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius-lg) !important;
    box-shadow: var(--shadow-card);
    padding: 1.35rem 1.4rem !important;
}

/* Section heading inside card */
.card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.9rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid var(--border-soft);
}

.card-title-group {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.card-step {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: var(--accent-soft);
    color: var(--accent) !important;
    font-size: 0.8rem;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.card-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin: 0;
}

.card-hint {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-muted) !important;
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft);
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
}

/* File uploader polish */
[data-testid="stFileUploader"] {
    margin-bottom: 0.55rem;
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-subtle) !important;
    border: 1.8px dashed var(--border-strong) !important;
    border-radius: var(--radius-md) !important;
    padding: 1.15rem 1rem !important;
    transition: all 0.2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent) !important;
    background: var(--accent-soft) !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #ffffff !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 0.35rem 0.9rem !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--text-secondary) !important;
}
[data-testid="stFileUploader"] section + div small,
[data-testid="stFileUploaderFileName"] {
    color: var(--text-primary) !important;
}

/* Image preview frame */
.preview-box {
    background:
        linear-gradient(45deg, #f1f5f9 25%, transparent 25%),
        linear-gradient(-45deg, #f1f5f9 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #f1f5f9 75%),
        linear-gradient(-45deg, transparent 75%, #f1f5f9 75%);
    background-size: 18px 18px;
    background-position: 0 0, 0 9px, 9px -9px, -9px 0;
    background-color: #f8fafc;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-md);
    padding: 0.75rem;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 290px;
    max-height: 360px;
    overflow: hidden;
    margin: 0.45rem 0 0.75rem 0;
}

.preview-box img {
    max-width: 100%;
    max-height: 330px;
    object-fit: contain;
    border-radius: 9px;
    box-shadow: 0 6px 20px -10px rgba(15, 23, 42, 0.35);
}

.preview-placeholder {
    border: 1.5px dashed var(--border-strong);
    background: var(--bg-subtle);
    border-radius: var(--radius-md);
    padding: 2.8rem 1.25rem;
    text-align: center;
    margin: 0.45rem 0 0.75rem 0;
}

.preview-placeholder-icon {
    font-size: 2.15rem;
    margin-bottom: 0.5rem;
    line-height: 1;
}

.preview-placeholder-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin-bottom: 0.25rem;
}

.preview-placeholder-desc {
    font-size: 0.82rem;
    color: var(--text-muted) !important;
}

/* Metadata row */
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.9rem;
}

.meta-pill {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-secondary) !important;
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    padding: 0.28rem 0.62rem;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Primary button */
button[kind="primary"] {
    background: linear-gradient(135deg, #ee4d2d 0%, #ff6b3d 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.68rem 1.2rem !important;
    font-weight: 700 !important;
    font-size: 0.94rem !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 8px 20px -8px rgba(238, 77, 45, 0.58) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease !important;
}
button[kind="primary"] p, button[kind="primary"] span {
    color: #ffffff !important;
    font-weight: 700 !important;
}
button[kind="primary"]:hover:not(:disabled) {
    transform: translateY(-1px);
    box-shadow: 0 12px 24px -8px rgba(238, 77, 45, 0.68) !important;
    filter: brightness(1.03);
}
button[kind="primary"]:disabled {
    background: #e2e8f0 !important;
    box-shadow: none !important;
}
button[kind="primary"]:disabled p {
    color: #94a3b8 !important;
}

/* Empty state on result panel */
.empty-result {
    background: var(--bg-subtle);
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius-md);
    padding: 3.1rem 1.5rem;
    text-align: center;
    margin: 0.45rem 0;
}
.empty-icon-circle {
    width: 60px;
    height: 60px;
    border-radius: 16px;
    background: #ffffff;
    border: 1px solid var(--border-soft);
    box-shadow: 0 4px 14px -8px rgba(15, 23, 42, 0.25);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.65rem;
    margin-bottom: 0.95rem;
}
.empty-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin-bottom: 0.35rem;
}
.empty-desc {
    max-width: 310px;
    margin: 0 auto 1.25rem auto;
    font-size: 0.85rem;
    line-height: 1.5;
    color: var(--text-muted) !important;
}
.empty-steps {
    display: inline-flex;
    flex-direction: column;
    gap: 0.4rem;
    text-align: left;
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: 11px;
    padding: 0.7rem 1rem;
    font-size: 0.8rem;
    color: var(--text-secondary) !important;
}

/* Top prediction spotlight card */
.result-hero {
    background: linear-gradient(135deg, #fff8f6 0%, #ffffff 65%);
    border: 1.5px solid var(--accent-border);
    border-radius: 14px;
    padding: 1.15rem 1.2rem;
    margin-bottom: 1.2rem;
    position: relative;
}
.result-eyebrow {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.7rem;
}
.result-kicker {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent) !important;
}
.conf-badge {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.2rem 0.62rem;
    border-radius: 999px;
}
.conf-high {
    background: var(--success-soft);
    color: var(--success) !important;
    border: 1px solid #a7f3d0;
}
.conf-med {
    background: var(--warning-soft);
    color: var(--warning) !important;
    border: 1px solid #fde68a;
}
.conf-low {
    background: var(--danger-soft);
    color: var(--danger) !important;
    border: 1px solid #fecaca;
}

.result-main {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.9rem;
    flex-wrap: wrap;
}
.result-identity {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.result-emoji {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background: #ffffff;
    border: 1px solid var(--accent-border);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.65rem;
    flex-shrink: 0;
    box-shadow: 0 6px 14px -10px rgba(238, 77, 45, 0.55);
}
.result-label {
    font-size: 1.28rem;
    font-weight: 800;
    color: var(--text-primary) !important;
    line-height: 1.2;
}
.result-raw {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-muted) !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    margin-top: 0.2rem;
}
.result-score {
    text-align: right;
}
.result-percent {
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--accent) !important;
    line-height: 1.05;
    letter-spacing: -0.02em;
}
.result-score-label {
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--text-muted) !important;
}

/* Probability ranking list */
.rank-heading {
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin: 0.2rem 0 0.7rem 0;
}

.prob-item {
    margin-bottom: 0.8rem;
}
.prob-item:last-child {
    margin-bottom: 0.25rem;
}
.prob-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.32rem;
}
.prob-left {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    min-width: 0;
}
.rank-tag {
    font-size: 0.68rem;
    font-weight: 800;
    min-width: 24px;
    text-align: center;
    padding: 0.14rem 0.38rem;
    border-radius: 6px;
    background: var(--bg-subtle);
    color: var(--text-muted) !important;
    border: 1px solid var(--border-soft);
}
.rank-tag-1 {
    background: var(--accent-soft);
    color: var(--accent) !important;
    border-color: var(--accent-border);
}
.prob-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.prob-val {
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
}
.prob-track {
    width: 100%;
    height: 9px;
    background: #edf1f7;
    border-radius: 999px;
    overflow: hidden;
}
.prob-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.45s ease;
}
.prob-fill-primary {
    background: linear-gradient(90deg, #ee4d2d 0%, #ff824f 100%);
}
.prob-fill-secondary {
    background: linear-gradient(90deg, #64748b 0%, #94a3b8 100%);
}
.prob-fill-muted {
    background: #cbd5e1;
}

/* Expander styling */
[data-testid="stExpander"] {
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft) !important;
    border-radius: 12px !important;
    margin-top: 0.9rem;
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    font-size: 0.85rem;
    color: var(--text-primary) !important;
}

/* Bottom categories & model specs */
.section-strip {
    margin-top: 1.5rem;
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-card);
    padding: 1.15rem 1.4rem;
}

.strip-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted) !important;
    margin-bottom: 0.7rem;
}

.chip-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.48rem;
}

.cat-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 0.35rem 0.78rem;
    border-radius: 999px;
    background: var(--bg-subtle);
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-soft);
    transition: all 0.2s ease;
}

.cat-chip-active {
    background: var(--accent-soft);
    color: var(--accent) !important;
    border-color: var(--accent-border);
    box-shadow: 0 3px 10px -5px rgba(238, 77, 45, 0.45);
}

.specs-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-top: 1rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border-soft);
}

.spec-card {
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
}

.spec-k {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text-muted) !important;
    margin-bottom: 0.18rem;
}

.spec-v {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text-primary) !important;
}

.app-footer {
    text-align: center;
    font-size: 0.78rem;
    color: var(--text-muted) !important;
    margin-top: 1.4rem;
}

@media (max-width: 768px) {
    .specs-grid {
        grid-template-columns: 1fr;
    }
    .result-score {
        text-align: left;
    }
}
</style>
"""


def get_category_display(raw_name: str) -> tuple[str, str]:
    if raw_name in CATEGORY_META:
        return CATEGORY_META[raw_name]
    return ("🏷️", raw_name.replace("_", " "))


def get_confidence_meta(confidence_pct: float) -> tuple[str, str]:
    if confidence_pct >= 80:
        return ("Keyakinan Tinggi", "conf-high")
    if confidence_pct >= 50:
        return ("Cukup Yakin", "conf-med")
    return ("Perlu Cek Ulang", "conf-low")


def image_to_data_uri(image: Image.Image) -> str:
    preview = image.copy()
    preview.thumbnail((800, 800))
    buf = io.BytesIO()
    preview.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


def predict_image(model, image: Image.Image) -> np.ndarray:
    # Preprocessing sesuai pipeline Colab EfficientNetV2B2 (260x260, rentang 0-255 tanpa /255.0)
    img_resized = image.resize((260, 260))
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    return model(img_batch, training=False).numpy()[0]


def render_prob_bar(rank: int, raw_name: str, prob: float) -> str:
    emoji, label = get_category_display(raw_name)
    pct = float(prob) * 100.0
    width_pct = max(pct, 1.2) if pct > 0 else 0.0
    tag_cls = "rank-tag rank-tag-1" if rank == 1 else "rank-tag"
    if rank == 1:
        fill_cls = "prob-fill prob-fill-primary"
    elif rank <= 3:
        fill_cls = "prob-fill prob-fill-secondary"
    else:
        fill_cls = "prob-fill prob-fill-muted"
    return (
        f'<div class="prob-item">'
        f'  <div class="prob-top">'
        f'    <div class="prob-left">'
        f'      <span class="{tag_cls}">#{rank}</span>'
        f'      <span class="prob-name">{emoji} {html.escape(label)}</span>'
        f'    </div>'
        f'    <span class="prob-val">{pct:.2f}%</span>'
        f'  </div>'
        f'  <div class="prob-track">'
        f'    <div class="{fill_cls}" style="width: {width_pct:.2f}%;"></div>'
        f'  </div>'
        f'</div>'
    )


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

model, class_names = load_assets()

# Hero section
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-badge"><span class="hero-dot"></span> EfficientNetV2B2 &bull; 9 Kategori Produk</div>
        <h1 class="hero-title">Klasifikasi Produk <span>E-Commerce</span></h1>
        <p class="hero-subtitle">
            Unggah foto produk untuk mengidentifikasi kategorinya secara otomatis lengkap dengan tingkat keyakinan dan peringkat probabilitas model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1.05, 1.0], gap="large")

current_prediction = None
current_file_sig = None

with left_col:
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-header">
                <div class="card-title-group">
                    <span class="card-step">1</span>
                    <h3 class="card-title">Unggah Foto Produk</h3>
                </div>
                <span class="card-hint">JPG &bull; JPEG &bull; PNG</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Pilih atau seret gambar produk ke sini",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            current_file_sig = f"{uploaded_file.name}:{len(file_bytes)}"

            # Reset previous result when a different image is uploaded
            if st.session_state.get("last_file_sig") != current_file_sig:
                st.session_state["last_file_sig"] = current_file_sig
                st.session_state["predictions"] = None

            orig_image = Image.open(io.BytesIO(file_bytes))
            img_format = orig_image.format or uploaded_file.type.split("/")[-1].upper()
            orig_w, orig_h = orig_image.size
            image_rgb = orig_image.convert("RGB")
            size_kb = len(file_bytes) / 1024

            data_uri = image_to_data_uri(image_rgb)
            safe_name = html.escape(uploaded_file.name)

            st.markdown(
                f"""
                <div class="preview-box">
                    <img src="{data_uri}" alt="Pratinjau produk" />
                </div>
                <div class="meta-row">
                    <span class="meta-pill">📄 {safe_name}</span>
                    <span class="meta-pill">📐 {orig_w} &times; {orig_h} px</span>
                    <span class="meta-pill">💾 {size_kb:.1f} KB &bull; {html.escape(str(img_format))}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(
                "Analisis & Prediksi Kategori",
                type="primary",
                icon="🔍",
                width="stretch",
            ):
                with st.spinner("Menganalisis gambar dengan EfficientNetV2B2..."):
                    st.session_state["predictions"] = predict_image(model, image_rgb)

            current_prediction = st.session_state.get("predictions")
        else:
            st.session_state["last_file_sig"] = None
            st.session_state["predictions"] = None

            st.markdown(
                """
                <div class="preview-placeholder">
                    <div class="preview-placeholder-icon">🖼️</div>
                    <div class="preview-placeholder-title">Belum ada foto produk</div>
                    <div class="preview-placeholder-desc">
                        Gunakan foto produk yang jelas dengan pencahayaan baik untuk akurasi terbaik.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.button(
                "Analisis & Prediksi Kategori",
                type="primary",
                icon="🔍",
                width="stretch",
                disabled=True,
            )

top_class_raw = None

with right_col:
    with st.container(border=True):
        st.markdown(
            """
            <div class="card-header">
                <div class="card-title-group">
                    <span class="card-step">2</span>
                    <h3 class="card-title">Hasil Klasifikasi</h3>
                </div>
                <span class="card-hint">Top-3 Skor</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if current_prediction is None:
            if uploaded_file is not None:
                empty_title = "Foto siap dianalisis"
                empty_desc = "Klik tombol Analisis & Prediksi Kategori di panel kiri untuk melihat hasil klasifikasi model."
                empty_icon = "⚡"
            else:
                empty_title = "Menunggu gambar produk"
                empty_desc = "Hasil prediksi kategori beserta tingkat keyakinan model akan ditampilkan di sini."
                empty_icon = "📊"

            st.markdown(
                f"""
                <div class="empty-result">
                    <div class="empty-icon-circle">{empty_icon}</div>
                    <div class="empty-title">{empty_title}</div>
                    <div class="empty-desc">{empty_desc}</div>
                    <div class="empty-steps">
                        <span>1. Unggah gambar produk (JPG / PNG)</span>
                        <span>2. Klik <strong>Analisis &amp; Prediksi Kategori</strong></span>
                        <span>3. Cek hasil Top-3 &amp; distribusi kelas</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            sorted_indices = np.argsort(current_prediction)[::-1]
            top_idx = int(sorted_indices[0])
            top_class_raw = class_names[top_idx]
            top_emoji, top_label = get_category_display(top_class_raw)
            top_conf = float(current_prediction[top_idx]) * 100.0
            conf_label, conf_cls = get_confidence_meta(top_conf)

            st.markdown(
                f"""
                <div class="result-hero">
                    <div class="result-eyebrow">
                        <span class="result-kicker">Kategori Terdeteksi</span>
                        <span class="conf-badge {conf_cls}">{conf_label}</span>
                    </div>
                    <div class="result-main">
                        <div class="result-identity">
                            <span class="result-emoji">{top_emoji}</span>
                            <div>
                                <div class="result-label">{html.escape(top_label)}</div>
                                <div class="result-raw">{html.escape(top_class_raw)}</div>
                            </div>
                        </div>
                        <div class="result-score">
                            <div class="result-percent">{top_conf:.1f}%</div>
                            <div class="result-score-label">Confidence</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            top3_html = "".join(
                render_prob_bar(rank + 1, class_names[int(idx)], current_prediction[int(idx)])
                for rank, idx in enumerate(sorted_indices[:3])
            )
            st.markdown(
                f'<div class="rank-heading">Top-3 Probabilitas Kategori</div>{top3_html}',
                unsafe_allow_html=True,
            )

            with st.expander("Lihat distribusi semua 9 kategori"):
                all_html = "".join(
                    render_prob_bar(rank + 1, class_names[int(idx)], current_prediction[int(idx)])
                    for rank, idx in enumerate(sorted_indices)
                )
                st.markdown(all_html, unsafe_allow_html=True)

# Supported categories + model specs strip
chips_html = "".join(
    f'<span class="cat-chip {"cat-chip-active" if name == top_class_raw else ""}">'
    f'{get_category_display(name)[0]} {html.escape(get_category_display(name)[1])}'
    f'</span>'
    for name in class_names
)

st.markdown(
    f"""
    <div class="section-strip">
        <div class="strip-label">Kategori yang Didukung</div>
        <div class="chip-grid">{chips_html}</div>
        <div class="specs-grid">
            <div class="spec-card">
                <div class="spec-k">Arsitektur Model</div>
                <div class="spec-v">EfficientNetV2B2</div>
            </div>
            <div class="spec-card">
                <div class="spec-k">Resolusi Input</div>
                <div class="spec-v">260 &times; 260 px (RGB 0–255)</div>
            </div>
            <div class="spec-card">
                <div class="spec-k">Jumlah Kelas</div>
                <div class="spec-v">{len(class_names)} Kategori Produk</div>
            </div>
        </div>
    </div>
    <div class="app-footer">
        Klasifikasi Produk E-Commerce &bull; Dibangun dengan Streamlit &amp; TensorFlow
    </div>
    """,
    unsafe_allow_html=True,
)
