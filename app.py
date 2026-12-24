import os, json, base64
import numpy as np
import cv2
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "index")
IMG = 224
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)

st.set_page_config(
    page_title="NeuroCBIR · MRI Tumor Otak",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CAPSULE_URL = "https://codeocean.com/capsule/0040510/tree/v1"
CLS_COLOR = {
    "glioma": "#D9483B",
    "meningioma": "#0E7490",
    "notumor": "#64748B",
    "pituitary": "#7C3AED",
}
CLS_LABEL = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}
MODEL_DESC = {
    "MobileNetV2": "mAP tertinggi (0.487) · 6.0 ms/citra",
    "ResNet50": "Fitur 2048-d · mAP 0.480 · 16.5 ms",
    "VGG16": "Fitur ringkas 512-d · P@10 0.810",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent; height: 0;}
.stApp {background-color: #F3F5F9;}
.block-container {max-width: 1440px; padding: 1.1rem 2rem 2rem 2rem;}
@media (max-width: 768px) {.block-container {padding: .8rem 1rem 1.5rem 1rem;}}

/* Top Navbar */
.topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    background: #FFFFFF; border: 1px solid #E6ECF4; border-radius: 22px;
    padding: .75rem 1.35rem; margin-bottom: 1.1rem;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.03);
}
.brand {display: flex; align-items: center; gap: .7rem;}
.brand-icon {
    width: 38px; height: 38px; border-radius: 12px; background: #EFF6FF;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.brand-name {font-size: 1.2rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em; line-height: 1.1;}
.brand-sub {font-size: .74rem; color: #64748B; font-weight: 500;}
.top-right {display: flex; align-items: center; gap: .6rem; flex-wrap: wrap;}
.status-pill {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 999px;
    padding: .38rem .85rem; font-size: .78rem; font-weight: 600; color: #334155;
    display: inline-flex; align-items: center; gap: .4rem;
}
.dot-live {width: 8px; height: 8px; border-radius: 50%; background: #0F6DF0; display: inline-block;}
.capsule-btn {
    background: #EFF6FF; color: #0F6DF0 !important; border: 1px solid #BFDBFE;
    border-radius: 999px; padding: .38rem .9rem; font-size: .78rem; font-weight: 700;
    text-decoration: none !important; transition: all .15s ease;
}
.capsule-btn:hover {background: #0F6DF0; color: #FFFFFF !important; border-color: #0F6DF0;}

/* Pill Nav Buttons */
div[data-testid="stHorizontalBlock"].nav-row {margin-bottom: 0;}
.stButton > button {
    border-radius: 14px !important; font-weight: 600 !important;
    transition: all .15s ease !important;
}
.stButton > button[kind="primary"] {
    background: #0F6DF0 !important; border: 1px solid #0F6DF0 !important; color: #FFFFFF !important;
    box-shadow: 0 6px 16px rgba(15, 109, 240, 0.22) !important;
}
.stButton > button[kind="secondary"] {
    background: #F8FAFC !important; border: 1px solid #E6ECF4 !important; color: #0F172A !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #EFF6FF !important; border-color: #BFDBFE !important; color: #0F6DF0 !important;
}

/* Bento Card */
.bento {
    background: #FFFFFF; border: 1px solid #E6ECF4; border-radius: 22px;
    padding: 1.1rem 1.15rem; margin-bottom: 1rem;
    box-shadow: 0 2px 14px rgba(15, 23, 42, 0.03);
}
.bento-head {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: .85rem;
}
.bento-title {font-size: 1.02rem; font-weight: 700; color: #0F172A; letter-spacing: -0.01em;}
.bento-icon-btn {
    width: 28px; height: 28px; border-radius: 999px; background: #F8FAFC;
    border: 1px solid #E6ECF4; display: inline-flex; align-items: center;
    justify-content: center; color: #475569; font-size: .8rem; font-weight: 700;
}

/* 2x2 Live Metrics Grid */
.mgrid {display: grid; grid-template-columns: repeat(2, 1fr); gap: .65rem;}
.mcard {
    background: #F8FAFC; border: 1px solid #EDF2F7; border-radius: 16px;
    padding: .75rem .85rem;
}
.mtop {display: flex; align-items: center; gap: .45rem; margin-bottom: .45rem;}
.micon {
    width: 26px; height: 26px; border-radius: 8px; background: #EFF6FF; color: #0F6DF0;
    display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; font-weight: 700;
}
.mlabel {font-size: .74rem; color: #475569; font-weight: 600; line-height: 1.2;}
.mval {font-size: 1.45rem; font-weight: 800; color: #0F6DF0; line-height: 1.1;}
.munit {font-size: .74rem; font-weight: 600; color: #64748B; margin-left: .2rem;}

/* Center Hero Stage */
.stage {
    position: relative;
    background: radial-gradient(circle at 50% 45%, #FFFFFF 0%, #EDF2F8 100%);
    border: 1px solid #E6ECF4; border-radius: 22px;
    padding: 1.15rem 1.2rem 1.35rem 1.2rem; margin-bottom: 1rem;
    box-shadow: 0 2px 14px rgba(15, 23, 42, 0.03);
    min-height: 310px; display: flex; flex-direction: column; justify-content: space-between;
}
.stage-top {display: flex; justify-content: space-between; align-items: center; gap: .5rem; flex-wrap: wrap;}
.stage-badge {
    background: rgba(255,255,255,0.92); border: 1px solid #E2E8F0; border-radius: 999px;
    padding: .28rem .75rem; font-size: .75rem; font-weight: 700; color: #0F172A;
}
.stage-badge.blue {background: #EFF6FF; border-color: #BFDBFE; color: #0F6DF0;}
.stage-body {
    display: flex; align-items: center; justify-content: center; gap: 1.2rem;
    padding: .8rem 0; flex-wrap: wrap;
}
.stage-img-wrap {
    background: #0F172A; padding: 6px; border-radius: 20px;
    box-shadow: 0 14px 32px rgba(15, 23, 42, 0.14);
    border: 3px solid #FFFFFF;
}
.stage-img-wrap img {width: 210px; height: 210px; object-fit: cover; border-radius: 14px; display: block;}
.stage-float {
    background: rgba(255, 255, 255, 0.92); backdrop-filter: blur(10px);
    border: 1px solid #E2E8F0; border-radius: 16px; padding: .8rem 1rem;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08); min-width: 195px;
}
.sf-head {display: flex; align-items: center; gap: .4rem; font-size: .78rem; font-weight: 700; color: #0F172A; margin-bottom: .45rem;}
.sf-dot {width: 9px; height: 9px; border-radius: 50%; background: #0F6DF0;}
.sf-box {background: #F8FAFC; border: 1px solid #EDF2F7; border-radius: 11px; padding: .5rem .7rem;}
.sf-title {font-size: .88rem; font-weight: 700; color: #0F172A;}
.sf-sub {font-size: .75rem; color: #64748B; margin-top: .12rem;}

/* Retrieval Grid */
.rgrid {display: grid; grid-template-columns: repeat(5, 1fr); gap: .7rem;}
@media (max-width: 1100px) {.rgrid {grid-template-columns: repeat(3, 1fr);}}
@media (max-width: 600px) {.rgrid {grid-template-columns: repeat(2, 1fr);}}
.rcard {
    background: #F8FAFC; border: 1.5px solid #E6ECF4; border-radius: 16px;
    padding: .5rem; transition: transform .15s ease, border-color .15s ease;
}
.rcard.top1 {background: #FFFFFF; border: 2px solid #0F6DF0; box-shadow: 0 6px 16px rgba(15, 109, 240, 0.12);}
.rcard img {width: 100%; border-radius: 11px; display: block;}
.rtop {display: flex; justify-content: space-between; align-items: center; margin: .45rem 0 .3rem 0;}
.rank {font-weight: 800; color: #0F172A; font-size: .82rem;}
.pill {color: #fff; border-radius: 999px; padding: .12rem .52rem; font-size: .68rem; font-weight: 700;}
.bar {height: 5px; background: #E2E8F0; border-radius: 999px; overflow: hidden;}
.bar > div {height: 100%; background: #0F6DF0; border-radius: 999px;}
.score {font-size: .72rem; color: #64748B; font-weight: 600; margin-top: .28rem;}

/* Right Panel: Class Composition List (Wellness Programs style) */
.clist {display: flex; flex-direction: column; gap: .55rem;}
.citem {
    display: flex; align-items: center; justify-content: space-between; gap: .7rem;
    background: #F8FAFC; border: 1px solid #EDF2F7; border-radius: 14px;
    padding: .6rem .8rem;
}
.citem-left {display: flex; align-items: center; gap: .65rem;}
.cicon {
    width: 34px; height: 34px; border-radius: 10px; background: #EFF6FF;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.cdot {width: 11px; height: 11px; border-radius: 50%;}
.cname {font-size: .85rem; font-weight: 700; color: #0F172A; line-height: 1.2;}
.csub {font-size: .73rem; color: #64748B;}
.cval {font-size: .9rem; font-weight: 800; color: #0F6DF0; white-space: nowrap;}

.note-box {
    border-left: 4px solid #0F6DF0; background: #EFF6FF; padding: .7rem .95rem;
    border-radius: 12px; font-size: .82rem; color: #1E3A8A; margin-top: .8rem;
}
.foot {
    margin-top: 1.5rem; padding: 1rem 1.2rem; background: #FFFFFF; border: 1px solid #E6ECF4;
    border-radius: 18px; display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: .5rem; font-size: .82rem; color: #64748B;
}
.foot a {color: #0F6DF0; text-decoration: none; font-weight: 700;}
.foot a:hover {text-decoration: underline;}

/* Streamlit container border styling */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF; border: 1px solid #E6ECF4 !important;
    border-radius: 22px !important; box-shadow: 0 2px 14px rgba(15, 23, 42, 0.03);
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- preprocessing (sama dengan eksperimen) ----------
def to_rgb224(arr_bgr):
    im = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_LINEAR)


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def l2n(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


# ---------- sumber daya (di-cache) ----------
@st.cache_resource(show_spinner="Memuat model ImageNet...")
def get_model(name):
    import tensorflow as tf
    specs = {
        "ResNet50": (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input),
        "MobileNetV2": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
        "VGG16": (tf.keras.applications.VGG16, tf.keras.applications.vgg16.preprocess_input),
    }
    ctor, pre = specs[name]
    m = ctor(weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG, IMG, 3))
    m.trainable = False
    return m, pre


@st.cache_resource(show_spinner="Memuat indeks galeri...")
def get_gallery():
    meta = json.load(open(os.path.join(INDEX, "meta.json")))
    g = np.load(os.path.join(INDEX, "galeri.npz"))
    lens = g["lens"]
    blob = g["thumbs"].tobytes()
    offs = np.concatenate([[0], np.cumsum(lens)])
    return meta, g["labels"].astype(int), blob, offs


@st.cache_resource(show_spinner=False)
def get_features(name):
    z = np.load(os.path.join(INDEX, f"{name}.npz"))
    return {"base": z["base"].astype("float32"), "clahe": z["clahe"].astype("float32")}


AUG_FILES = {n: os.path.join(INDEX, f"aug_{n}.npz") for n in ["ResNet50", "MobileNetV2", "VGG16"]}
HAS_AUG = all(os.path.exists(p) for p in AUG_FILES.values())


@st.cache_resource(show_spinner=False)
def get_aug(name):
    """Fitur salinan teraugmentasi galeri (float16, sudah L2-normal), dibuat oleh notebook Colab."""
    z = np.load(AUG_FILES[name])
    return {"aug": z["aug"], "clahe_aug": z["clahe_aug"]}


def thumb_b64(blob, offs, i):
    """Thumbnail JPEG galeri langsung sebagai data URI (tanpa decode ulang)."""
    return "data:image/jpeg;base64," + base64.b64encode(blob[offs[i]:offs[i + 1]]).decode()


def rgb_b64(img_rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def extract(name, img_rgb):
    model, pre = get_model(name)
    x = pre(img_rgb[None].astype("float32"))
    return np.asarray(model.predict_on_batch(x), dtype="float32")


def pill(cls):
    return f'<span class="pill" style="background:{CLS_COLOR.get(cls, "#555")}">{cls}</span>'


# ---------- state navigasi & model ----------
if "page" not in st.session_state:
    st.session_state["page"] = "cari"
if "model_name" not in st.session_state:
    st.session_state["model_name"] = "MobileNetV2"

# ---------- top navbar ----------
st.markdown(
    f"""
<div class="topbar">
  <div class="brand">
    <div class="brand-icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0F6DF0" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <rect x="3" y="3" width="7" height="7" rx="2"></rect>
        <rect x="14" y="3" width="7" height="7" rx="2"></rect>
        <rect x="3" y="14" width="7" height="7" rx="2"></rect>
        <circle cx="17.5" cy="17.5" r="3.5"></circle>
      </svg>
    </div>
    <div>
      <div class="brand-name">NeuroCBIR</div>
      <div class="brand-sub">Temu Kembali Citra MRI Tumor Otak</div>
    </div>
  </div>
  <div class="top-right">
    <span class="status-pill"><span class="dot-live"></span> 5.600 Galeri · 4 Kelas</span>
    <a class="capsule-btn" href="{CAPSULE_URL}" target="_blank">Code Ocean Capsule ↗</a>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

nav_l, nav_c1, nav_c2, nav_r = st.columns([1.4, 0.9, 1.1, 1.4])
if nav_c1.button(
    "Cari Citra MRI",
    type="primary" if st.session_state["page"] == "cari" else "secondary",
    use_container_width=True,
):
    st.session_state["page"] = "cari"
    st.rerun()
if nav_c2.button(
    "Hasil Evaluasi (3 Skenario)",
    type="primary" if st.session_state["page"] == "hasil" else "secondary",
    use_container_width=True,
):
    st.session_state["page"] = "hasil"
    st.rerun()

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

if not os.path.exists(os.path.join(INDEX, "meta.json")):
    st.error(
        "Folder `index/` belum ada. Jalankan capsule (`bash run`), lalu salin isi `results/app_index/` "
        "ke `index/` sebelum deploy."
    )
    st.stop()

meta, labels, blob, offs = get_gallery()
classes = meta["classes"]


def halaman_cari():
    """Tampilan bento dashboard interaktif untuk CBIR MRI Tumor Otak."""
    col_left, col_center, col_right = st.columns([1.05, 1.85, 1.15], gap="medium")

    # ---------- KOLOM KIRI: Metrik Dataset & Pemilih Model CNN ----------
    with col_left:
        st.markdown(
            """
        <div class="bento">
          <div class="bento-head">
            <span class="bento-title">Metrik Sistem & Dataset</span>
            <span class="bento-icon-btn">↗</span>
          </div>
          <div class="mgrid">
            <div class="mcard">
              <div class="mtop"><span class="micon">▣</span><span class="mlabel">Galeri Training</span></div>
              <div><span class="mval">5.600</span><span class="munit">citra</span></div>
            </div>
            <div class="mcard">
              <div class="mtop"><span class="micon">◎</span><span class="mlabel">Kueri Testing</span></div>
              <div><span class="mval">1.600</span><span class="munit">citra</span></div>
            </div>
            <div class="mcard">
              <div class="mtop"><span class="micon">◫</span><span class="mlabel">Model CNN</span></div>
              <div><span class="mval">3</span><span class="munit">arsitektur</span></div>
            </div>
            <div class="mcard">
              <div class="mtop"><span class="micon">✦</span><span class="mlabel">Skenario</span></div>
              <div><span class="mval">3</span><span class="munit">uji</span></div>
            </div>
          </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(
                """
            <div class="bento-head" style="margin-bottom:.55rem;">
              <span class="bento-title">Model Ekstraktor CNN</span>
              <span class="bento-icon-btn">CNN</span>
            </div>
            """,
                unsafe_allow_html=True,
            )
            for m_name in meta["model_names"]:
                active = st.session_state["model_name"] == m_name
                btn_label = f"{m_name}  ·  {MODEL_DESC.get(m_name, '')}"
                if st.button(
                    btn_label,
                    key=f"mdl_{m_name}",
                    type="primary" if active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["model_name"] = m_name
                    st.rerun()

    model_name = st.session_state["model_name"]

    # ---------- KOLOM KANAN (bagian atas): Pengaturan Kueri & Input ----------
    query, true_label, exclude = None, None, None
    with col_right:
        with st.container(border=True):
            st.markdown(
                """
            <div class="bento-head" style="margin-bottom:.4rem;">
              <span class="bento-title">Pengaturan Kueri</span>
              <span class="bento-icon-btn">⚙</span>
            </div>
            """,
                unsafe_allow_html=True,
            )
            if HAS_AUG:
                opts = [
                    "Skenario 1: citra asli",
                    "Skenario 2: augmentasi galeri",
                    "Skenario 3: CLAHE + augmentasi galeri",
                ]
            else:
                opts = ["Skenario 1: citra asli", "CLAHE tanpa augmentasi"]

            scen = st.radio("Skenario galeri", opts, index=0)
            k = st.slider("Jumlah hasil (K)", 1, 20, 10)

            tab_up, tab_sample = st.tabs(["Unggah MRI", "Sampel Galeri"])
            with tab_up:
                up = st.file_uploader("Citra MRI otak (JPG/PNG)", type=["jpg", "jpeg", "png"])
                if up is not None:
                    arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
                    if arr is None:
                        st.error("Berkas tidak dapat dibaca sebagai citra.")
                    else:
                        query = to_rgb224(arr)

            with tab_sample:
                st.caption("Leave-one-out: citra kueri dikeluarkan dari galeri agar Precision@K dapat dihitung.")
                cls_pick = st.selectbox("Kelas tumor", classes)
                idxs = np.where(labels == classes.index(cls_pick))[0]
                pick = st.number_input(f"Nomor citra (1–{len(idxs)})", 1, int(len(idxs)), 1)
                if st.button("Gunakan sebagai kueri", type="primary", use_container_width=True):
                    st.session_state["sample"] = int(idxs[pick - 1])
                if "sample" in st.session_state and query is None:
                    exclude = st.session_state["sample"]
                    true_label = classes[labels[exclude]]

    scen_id = (
        1 if scen.startswith("Skenario 1")
        else 2 if scen.startswith("Skenario 2")
        else 3 if scen.startswith("Skenario 3")
        else 0
    )
    use_clahe = scen_id in (0, 3)
    scen_short = {1: "Skenario 1", 2: "Skenario 2", 3: "Skenario 3", 0: "CLAHE"}[scen_id]

    # ---------- EKSEKUSI PENCARIAN ----------
    has_query = (query is not None) or (exclude is not None)
    if has_query:
        F = get_features(model_name)
        feats = F["clahe" if use_clahe else "base"]
        if scen_id == 2:
            sets = [F["base"], get_aug(model_name)["aug"].astype("float32")]
        elif scen_id == 3:
            sets = [F["clahe"], get_aug(model_name)["clahe_aug"].astype("float32")]
        else:
            sets = [feats]

        if query is not None:
            q_show = apply_clahe(query) if use_clahe else query
            q = l2n(extract(model_name, q_show))[0]
            q_src = rgb_b64(q_show)
            q_cap = "Citra unggahan" + (" (CLAHE)" if use_clahe else "")
        else:
            q = feats[exclude]
            q_src = thumb_b64(blob, offs, exclude)
            q_cap = f"Sampel galeri · {true_label}"

        sims_all = np.stack([G @ q for G in sets])
        sims, which = sims_all.max(0), sims_all.argmax(0)
        if exclude is not None:
            sims[exclude] = -np.inf
        top = np.argsort(-sims, kind="stable")[:k]

        got = [classes[labels[t]] for t in top]
        majority_cls = max(classes, key=lambda c: got.count(c))
        majority_cnt = got.count(majority_cls)
        top1_sim = float(sims[top[0]])

    # ---------- KOLOM TENGAH: Stage Kueri MRI & Panel Hasil Retrieval ----------
    with col_center:
        if has_query:
            if true_label:
                p_at_k = float(np.mean([g == true_label for g in got]))
                float_title = f"Precision@{k}: {p_at_k:.2f}"
                float_sub = f"Kelas asli: {true_label} · Top-1: {top1_sim:.3f}"
            else:
                float_title = f"Dominan: {CLS_LABEL.get(majority_cls, majority_cls)}"
                float_sub = f"{majority_cnt}/{k} hasil · Top-1: {top1_sim:.3f}"

            st.markdown(
                f"""
            <div class="stage">
              <div class="stage-top">
                <span class="stage-badge blue">● Kueri Aktif · {q_cap}</span>
                <span class="stage-badge">{model_name} · {scen_short}</span>
              </div>
              <div class="stage-body">
                <div class="stage-img-wrap">
                  <img src="{q_src}" alt="Query MRI"/>
                </div>
                <div class="stage-float">
                  <div class="sf-head"><span class="sf-dot"></span> Ringkasan Retrieval</div>
                  <div class="sf-box">
                    <div class="sf-title">{float_title}</div>
                    <div class="sf-sub">{float_sub}</div>
                  </div>
                </div>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            cards = []
            for j, t in enumerate(top):
                cls = classes[labels[t]]
                s = float(sims[t])
                w = max(0.0, min(1.0, s)) * 100
                aug_tag = " · aug" if len(sets) == 2 and which[t] == 1 else ""
                top1_cls = " top1" if j == 0 else ""
                cards.append(
                    f'<div class="rcard{top1_cls}"><img src="{thumb_b64(blob, offs, t)}"/>'
                    f'<div class="rtop"><span class="rank">#{j + 1}</span>{pill(cls)}</div>'
                    f'<div class="bar"><div style="width:{w:.0f}%"></div></div>'
                    f'<div class="score">cos {s:.3f}{aug_tag}</div></div>'
                )

            st.markdown(
                f"""
            <div class="bento">
              <div class="bento-head">
                <span class="bento-title">Top-{k} Citra Paling Mirip (Cosine Similarity)</span>
                <span class="bento-icon-btn">← →</span>
              </div>
              <div class="rgrid">{"".join(cards)}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            # Tampilan awal sebelum ada kueri: preview sampel galeri dari tiap kelas
            sample_thumbs = []
            for c_idx, cname in enumerate(classes):
                first_idx = int(np.where(labels == c_idx)[0][0])
                sample_thumbs.append(
                    f'<div class="rcard{" top1" if c_idx == 0 else ""}">'
                    f'<img src="{thumb_b64(blob, offs, first_idx)}"/>'
                    f'<div class="rtop"><span class="rank">{CLS_LABEL.get(cname, cname)}</span>{pill(cname)}</div>'
                    f'<div class="score">Sampel galeri</div></div>'
                )

            st.markdown(
                f"""
            <div class="stage">
              <div class="stage-top">
                <span class="stage-badge blue">● Siap Memindai</span>
                <span class="stage-badge">{model_name} · {scen_short}</span>
              </div>
              <div class="stage-body" style="flex-direction:column; text-align:center; padding: 2rem 1rem;">
                <div style="width:64px; height:64px; border-radius:18px; background:#EFF6FF; color:#0F6DF0;
                            display:flex; align-items:center; justify-content:center; font-size:1.8rem; margin-bottom:.4rem;">
                  🧠
                </div>
                <div style="font-size:1.08rem; font-weight:800; color:#0F172A;">
                  Unggah Citra MRI atau Pilih Sampel Galeri
                </div>
                <div style="font-size:.86rem; color:#64748B; max-width:420px;">
                  Gunakan panel <b>Pengaturan Kueri</b> di sebelah kanan untuk mengunggah citra MRI otak
                  atau memilih sampel dari 5.600 citra galeri.
                </div>
              </div>
            </div>
            <div class="bento">
              <div class="bento-head">
                <span class="bento-title">Pratinjau 4 Kelas Galeri MRI</span>
                <span class="bento-icon-btn">4</span>
              </div>
              <div class="rgrid" style="grid-template-columns: repeat(4, 1fr);">{"".join(sample_thumbs)}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # ---------- KOLOM KANAN (bagian bawah): Komposisi Kelas Hasil ----------
    with col_right:
        if has_query:
            items = []
            for c in classes:
                cnt = got.count(c)
                pct = int(round((cnt / k) * 100)) if k > 0 else 0
                color = CLS_COLOR.get(c, "#0F6DF0")
                items.append(
                    f'<div class="citem">'
                    f'  <div class="citem-left">'
                    f'    <div class="cicon"><span class="cdot" style="background:{color};"></span></div>'
                    f'    <div><div class="cname">{CLS_LABEL.get(c, c)}</div>'
                    f'    <div class="csub">{cnt} dari {k} citra</div></div>'
                    f'  </div>'
                    f'  <div class="cval">{pct}%</div>'
                    f'</div>'
                )

            st.markdown(
                f"""
            <div class="bento">
              <div class="bento-head">
                <span class="bento-title">Komposisi Kelas Hasil</span>
                <span class="bento-icon-btn">K={k}</span>
              </div>
              <div class="clist">{"".join(items)}</div>
              <div class="note-box">
                {"Precision@" + str(k) + " dihitung terhadap label asli sampel galeri." if true_label else "Citra unggahan tidak memiliki label; kemiripan visual tinggi tidak berarti diagnosis yang sama."}
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
            <div class="bento">
              <div class="bento-head">
                <span class="bento-title">Ringkasan Model</span>
                <span class="bento-icon-btn">i</span>
              </div>
              <div class="note-box" style="margin-top:0;">
                Tidak ada satu model yang unggul di semua metrik: <b>MobileNetV2</b> memiliki mAP tertinggi dan ekstraksi tercepat,
                <b>VGG16</b> berdimensi terkecil dengan P@10 tertinggi, dan <b>ResNet50</b> berada di tengah.
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )


HASIL = os.path.join(HERE, "hasil")
SKEN_NAMA = {
    1: "Skenario 1: citra asli",
    2: "Skenario 2: augmentasi galeri",
    3: "Skenario 3: CLAHE + augmentasi galeri",
}


def halaman_hasil():
    """Hasil evaluasi penelitian (dibaca dari keluaran capsule)."""
    import pandas as pd

    p = os.path.join(HASIL, "tabel_B_ringkasan_efisiensi.csv")
    if not os.path.exists(p):
        st.info("Folder `hasil/` belum ada.")
        return

    d = pd.read_csv(p)
    best_map = d.loc[d["mAP"].idxmax()]
    best_p10 = d.loc[d["P@10"].idxmax()]
    fastest = d.loc[d["Waktu ekstraksi (ms/citra)"].idxmin()]

    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown(
        f'<div class="bento"><div class="mlabel">mAP Tertinggi</div>'
        f'<div class="mval">{best_map["mAP"]:.4f}</div>'
        f'<div class="csub">{best_map["Model"]} · Skenario {int(best_map["Skenario"])}</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="bento"><div class="mlabel">P@10 Tertinggi</div>'
        f'<div class="mval">{best_p10["P@10"]:.4f}</div>'
        f'<div class="csub">{best_p10["Model"]} · Skenario {int(best_p10["Skenario"])}</div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        f'<div class="bento"><div class="mlabel">Ekstraksi Tercepat</div>'
        f'<div class="mval">{fastest["Waktu ekstraksi (ms/citra)"]:.2f} <span class="munit">ms</span></div>'
        f'<div class="csub">{fastest["Model"]} · Skenario {int(fastest["Skenario"])}</div></div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<div class="bento-head"><span class="bento-title">Ringkasan Tiga Skenario Evaluasi</span>'
            '<span class="bento-icon-btn">CSV</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Kueri = 1.600 citra Testing, galeri = 5.600 citra Training. Relevan = label kelas sama. "
            "Pada Skenario 2 dan 3 galeri berisi citra asli + satu salinan teraugmentasi (setiap citra sumber dihitung sekali)."
        )
        d_show = d.copy()
        d_show["Skenario"] = d_show["Skenario"].map(SKEN_NAMA)
        d_show = d_show[
            ["Skenario", "Model", "P@5", "P@10", "mAP", "Top-1 hit rate", "Waktu ekstraksi (ms/citra)", "Dimensi"]
        ]
        st.dataframe(d_show.round(4), hide_index=True, use_container_width=True)

        gp = os.path.join(HASIL, "grafik_perbandingan.png")
        if os.path.exists(gp):
            st.image(gp, caption="mAP dan waktu ekstraksi per skenario", use_container_width=True)

    with st.container(border=True):
        st.markdown(
            '<div class="bento-head"><span class="bento-title">Contoh Temu Kembali per Skenario</span>'
            '<span class="bento-icon-btn">PNG</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Satu kueri acak per kelas (sama untuk semua model dan skenario). Judul hijau = kelas sama dengan kueri, "
            "merah = berbeda, (aug) = salinan teraugmentasi."
        )
        a, b = st.columns(2)
        sk = a.radio("Skenario", [1, 2, 3], format_func=lambda i: SKEN_NAMA[i], horizontal=False)
        mdl = b.selectbox("Model", ["ResNet50", "MobileNetV2", "VGG16"], index=1, key="hasil_model")
        ip = os.path.join(HASIL, f"contoh_retrieval_{mdl}_skenario{sk}.png")
        if os.path.exists(ip):
            st.image(ip, use_container_width=True)
        st.markdown(
            (
                '<div class="note-box">Pencarian di halaman <b>Cari Citra MRI</b> mendukung ketiga skenario.</div>'
                if HAS_AUG
                else '<div class="note-box">Pencarian di halaman <b>Cari Citra MRI</b> memakai citra asli dan CLAHE tanpa augmentasi '
                'galeri. Skenario 2 dan 3 (dengan augmentasi) dievaluasi pada eksperimen dan ditampilkan di halaman ini.</div>'
            ),
            unsafe_allow_html=True,
        )


if st.session_state["page"] == "cari":
    halaman_cari()
else:
    halaman_hasil()

st.markdown(
    f"""
<div class="foot">
  <span><b>NeuroCBIR</b> · Fatimatus Zahroh · Intan Dwi Safrida · Agus Eko Minarno — Universitas Muhammadiyah Malang</span>
  <a href="{CAPSULE_URL}" target="_blank">Capsule Code Ocean ↗</a>
</div>
""",
    unsafe_allow_html=True,
)
