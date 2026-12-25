import os, json, base64
import numpy as np
import cv2
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "index")
HASIL = os.path.join(HERE, "hasil")
IMG = 224
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)

st.set_page_config(page_title="CBIR MRI Tumor Otak", layout="wide", initial_sidebar_state="collapsed")

CAPSULE_URL = "https://codeocean.com/capsule/0040510/tree/v1"
KAGGLE_URL = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset"
FIGSHARE_URL = "https://figshare.com/articles/dataset/brain_tumor_dataset/1512427"

CLS_COLOR = {"glioma": "#C0563B", "meningioma": "#0E7490", "notumor": "#6B7280", "pituitary": "#8A5FB0"}
CLS_LABEL = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumor", "pituitary": "Pituitary"}
PAGES = [("beranda", "Beranda"), ("cari", "Cari Citra"), ("hasil", "Hasil Penelitian"), ("tentang", "Tentang")]

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 100%; padding: 1.2rem 3rem 2rem 3rem;}
@media (max-width: 700px) {.block-container {padding: 1rem 1rem 2rem 1rem;}}

/* ---------- navbar ---------- */
.st-key-nav {background: transparent; border: none; border-bottom: 1px solid #DCE3EE; border-radius: 0;
             padding: .2rem 0 .8rem 0; margin-bottom: 1.4rem;}
.st-key-nav [data-testid="stHorizontalBlock"] {align-items: center;}
.st-key-nav a[data-testid="stPageLink-NavLink"] {justify-content: center; border-radius: 999px; padding: .5rem 1rem;
    text-decoration: none; background: transparent;}
.st-key-nav a[data-testid="stPageLink-NavLink"] p {color: #475569 !important; font-weight: 600 !important; margin: 0;}
.st-key-nav a[data-testid="stPageLink-NavLink"]:hover {background: #EFF6FF;}
.st-key-nav a[data-testid="stPageLink-NavLink"]:hover p {color: #1E40AF !important;}
.st-key-nav [class*="st-key-navon_"] a[data-testid="stPageLink-NavLink"] {background: #E4ECFA;}
.st-key-nav [class*="st-key-navon_"] a[data-testid="stPageLink-NavLink"] p {color: #1E40AF !important; font-weight: 700 !important;}
.brand {display: flex; align-items: center; gap: .6rem;}
.brand-mark {width: 38px; height: 38px; border-radius: 12px; background: #EFF6FF; border: 1px solid #DBEAFE;
             display: flex; align-items: center; justify-content: center;}
.brand-name {font-weight: 800; color: #0F172A; font-size: 1.05rem; line-height: 1.1;}
.brand-sub {font-size: .7rem; color: #64748B;}
.caps-link {display: inline-block; float: right; background: #EFF6FF; color: #1E40AF !important; border: 1px solid #BFDBFE;
            border-radius: 999px; padding: .38rem .95rem; font-size: .8rem; font-weight: 700; text-decoration: none !important;}
.caps-link:hover {background: #2563EB; color: #fff !important; border-color: #2563EB;}

/* ---------- beranda ---------- */
.st-key-hero {background: linear-gradient(135deg, #F4F7FD 0%, #E4ECFA 100%); border: 1px solid #DCE3EE;
              border-radius: 22px; padding: 2.2rem 2.4rem; margin-bottom: 1.2rem;}
.eyebrow {display: inline-block; font-family: ui-monospace, Consolas, monospace; font-size: .72rem; letter-spacing: .08em;
          text-transform: uppercase; color: #1E40AF; background: #fff; border: 1px solid #BFDBFE; border-radius: 999px;
          padding: .25rem .8rem; margin-bottom: 1rem;}
.h1big {font-size: 2.7rem; line-height: 1.15; font-weight: 800; color: #0F172A; margin: 0 0 .9rem 0; letter-spacing: -.02em;}
.h1big .hl {color: #2563EB;}
.lead {font-size: 1.02rem; color: #475569; max-width: 560px; margin-bottom: 1.2rem; line-height: 1.6;}
.collage {display: grid; grid-template-columns: repeat(2, 1fr); gap: .8rem;}
.ctile {position: relative; border-radius: 16px; overflow: hidden; background: #0F172A; aspect-ratio: 1 / 1;
        box-shadow: 0 8px 22px rgba(15,23,42,.14);}
.ctile img {width: 100%; height: 100%; object-fit: cover; display: block;}
.ctile .clab {position: absolute; left: .6rem; bottom: .6rem; background: rgba(15,23,42,.82); color: #fff;
              font-size: .74rem; font-weight: 600; padding: .18rem .6rem; border-radius: 8px;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid #DCE3EE; border-radius: 16px;
        background: #fff; margin-bottom: 1.4rem; overflow: hidden;}
.stat {padding: 1rem 1.3rem; border-right: 1px solid #DCE3EE;}
.stat:last-child {border-right: none;}
.stat b {display: block; font-size: 1.8rem; color: #1E40AF; line-height: 1.2;}
.stat span {font-family: ui-monospace, Consolas, monospace; font-size: .72rem; letter-spacing: .06em;
            text-transform: uppercase; color: #55637A;}
@media (max-width: 700px) {.stats {grid-template-columns: repeat(2, 1fr);} .stat {border-bottom: 1px solid #DCE3EE;}}
.sec {font-size: 1.15rem; font-weight: 700; color: #0F172A; margin: 1.4rem 0 .7rem 0;}
.cards {display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem;}
.cards.c3 {grid-template-columns: repeat(3, 1fr);}
.cards.c2 {grid-template-columns: repeat(2, 1fr);}
@media (max-width: 900px) {.cards, .cards.c3 {grid-template-columns: repeat(2, 1fr);}}
@media (max-width: 560px) {.cards, .cards.c3, .cards.c2 {grid-template-columns: 1fr;}}
.icard {border: 1px solid #DCE3EE; border-radius: 16px; background: #fff; padding: 1.1rem 1.2rem;
        box-shadow: 0 1px 2px rgba(15,23,42,.05);}
.icard .no {width: 30px; height: 30px; border-radius: 9px; background: #EFF6FF; color: #1E40AF; font-weight: 800;
            display: flex; align-items: center; justify-content: center; margin-bottom: .6rem; font-size: .9rem;}
.icard h4 {margin: 0 0 .35rem 0; font-size: 1rem; color: #0F172A;}
.icard p {margin: 0; font-size: .88rem; color: #55637A; line-height: 1.55;}
.icard .tag {display: inline-block; margin-top: .6rem; font-size: .74rem; font-weight: 600; color: #1E40AF;
             background: #EFF6FF; border-radius: 999px; padding: .15rem .65rem;}
.mrow {display: flex; gap: 1.1rem; margin-top: .7rem;}
.mrow div {font-size: .72rem; color: #64748B; font-family: ui-monospace, Consolas, monospace; text-transform: uppercase;
           letter-spacing: .04em;}
.mrow b {display: block; font-size: 1.15rem; color: #1E40AF; font-family: inherit; text-transform: none; letter-spacing: 0;}
.about p, .about li {font-size: .92rem; color: #334155; line-height: 1.7;}
.about ul {margin: .3rem 0 0 1.1rem; padding: 0;}
.warnbox {border-left: 4px solid #0F172A; background: #F1F5FB; padding: .9rem 1.1rem; border-radius: 8px; font-size: .9rem;
          color: #1E293B; line-height: 1.65;}
.warnbox ul {margin: .3rem 0 0 1.1rem; padding: 0;}

/* ---------- cari citra ---------- */
.qcard {border: 1px solid #DCE3EE; border-radius: 14px; padding: .8rem; background: #fff; text-align: center;}
.qcard img {width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 10px; display: block;}
.qcap {margin-top: .5rem; font-size: .85rem; color: #55637A;}
.grid {display: grid; grid-template-columns: repeat(5, 1fr); gap: .8rem;}
@media (max-width: 900px) {.grid {grid-template-columns: repeat(3, 1fr);}}
@media (max-width: 560px) {.grid {grid-template-columns: repeat(2, 1fr);}}
.rcard {border: 1px solid #DCE3EE; border-radius: 14px; padding: .55rem; background: #fff;
        box-shadow: 0 1px 2px rgba(15,23,42,.07);}
.rcard img {width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 9px; display: block;}
.rtop {display: flex; justify-content: space-between; align-items: center; margin: .45rem 0 .3rem 0;}
.rank {font-weight: 700; color: #0F172A; font-size: .9rem;}
.pill {color: #fff; border-radius: 999px; padding: .1rem .55rem; font-size: .72rem; font-weight: 600;}
.bar {height: 6px; background: #E3E9F3; border-radius: 999px; overflow: hidden;}
.bar > div {height: 100%; background: #2563EB;}
.score {font-size: .78rem; color: #55637A; margin-top: .25rem;}
.comp {display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .2rem;}
.cbox {border: 1px solid #DCE3EE; border-radius: 12px; padding: .5rem .9rem; background: #F6F8FC; font-size: .9rem;}
.cbox b {font-size: 1.15rem; color: #0F172A;}
.note {border-left: 4px solid #2563EB; background: #F1F5FB; padding: .7rem 1rem; border-radius: 6px;
       font-size: .88rem; color: #2B3A52; margin-top: 1.4rem;}
.foot {margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #DCE3EE; text-align: left;
       font-size: .85rem; color: #55637A;}
.foot a {color: #2563EB; text-decoration: none; font-weight: 600;}
.foot a:hover {text-decoration: underline;}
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
    lens = g["lens"]; blob = g["thumbs"].tobytes()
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
    """Fitur salinan teraugmentasi galeri (float16, sudah L2-normal), dibuat oleh buat_fitur_augmentasi.py."""
    z = np.load(AUG_FILES[name])
    return {"aug": z["aug"], "clahe_aug": z["clahe_aug"]}


@st.cache_data(show_spinner=False)
def get_tabel():
    import pandas as pd
    p = os.path.join(HASIL, "tabel_B_ringkasan_efisiensi.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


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


# =====================================================================
# BERANDA
# =====================================================================
def halaman_beranda():
    with st.container(key="hero"):
        left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                '<span class="eyebrow">Temu Kembali Citra · Informatika UMM</span>'
                '<div class="h1big">Temu kembali citra MRI tumor otak dengan <span class="hl">fitur CNN pralatih</span></div>'
                '<div class="lead">Unggah citra MRI otak, lalu sistem mencari citra yang paling mirip di galeri 5.600 citra '
                'memakai fitur ResNet50, MobileNetV2, atau VGG16 dan Cosine Similarity.</div>',
                unsafe_allow_html=True)
            b1, b2, _ = st.columns([1, 1.15, 1.2])
            if b1.button("Mulai mencari", key="hero_cari", type="primary", width="stretch"):
                st.switch_page(PAGE["cari"])
            if b2.button("Lihat hasil penelitian", key="hero_hasil", width="stretch"):
                st.switch_page(PAGE["hasil"])
        with right:
            tiles = []
            for c_idx, cname in enumerate(classes):
                i0 = int(np.where(labels == c_idx)[0][0])
                tiles.append(f'<div class="ctile"><img src="{thumb_b64(blob, offs, i0)}"/>'
                             f'<span class="clab">{CLS_LABEL.get(cname, cname)}</span></div>')
            st.markdown('<div class="collage">' + "".join(tiles) + '</div>', unsafe_allow_html=True)

    st.markdown(
        """
<div class="stats">
  <div class="stat"><b>5.600</b><span>citra galeri (Training)</span></div>
  <div class="stat"><b>1.600</b><span>citra kueri (Testing)</span></div>
  <div class="stat"><b>3</b><span>model CNN pralatih</span></div>
  <div class="stat"><b>3</b><span>skenario galeri</span></div>
</div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Cara kerja sistem</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="cards">
  <div class="icard"><div class="no">1</div><h4>Unggah kueri</h4>
    <p>Citra MRI diubah ke ukuran 224 × 224 piksel. Pada Skenario 3, CLAHE diterapkan lebih dulu.</p></div>
  <div class="icard"><div class="no">2</div><h4>Ekstraksi fitur</h4>
    <p>CNN pralatih ImageNet (tanpa pelatihan ulang) dengan Global Average Pooling menghasilkan satu vektor fitur.</p></div>
  <div class="icard"><div class="no">3</div><h4>Cosine Similarity</h4>
    <p>Vektor kueri dan 5.600 vektor galeri dinormalisasi L2, lalu dibandingkan dengan perkalian titik.</p></div>
  <div class="icard"><div class="no">4</div><h4>Peringkat Top-K</h4>
    <p>K citra dengan skor tertinggi ditampilkan beserta kelas dan nilai kemiripannya.</p></div>
</div>""", unsafe_allow_html=True)

    # ---- tiga model (angka dibaca dari hasil capsule, Skenario 1) ----
    st.markdown('<div class="sec">Tiga model dibandingkan</div>', unsafe_allow_html=True)
    d = get_tabel()
    info = {
        "ResNet50": "Berada di tengah pada mAP, waktu, dan dimensi fitur.",
        "MobileNetV2": "mAP tertinggi dan ekstraksi tercepat.",
        "VGG16": "Fitur paling kecil, dan P@5, P@10, serta Top-1 sedikit tertinggi.",
    }
    cards = []
    for m in ["ResNet50", "MobileNetV2", "VGG16"]:
        stats = ""
        if d is not None:
            r = d[(d["Skenario"] == 1) & (d["Model"] == m)]
            if len(r):
                r = r.iloc[0]
                stats = (f'<div class="mrow"><div><b>{r["mAP"]:.4f}</b>mAP</div>'
                         f'<div><b>{r["Waktu ekstraksi (ms/citra)"]:.1f} ms</b>per citra</div>'
                         f'<div><b>{int(r["Dimensi"])}</b>dimensi</div></div>')
        cards.append(f'<div class="icard"><h4>{m}</h4><p>{info[m]}</p>{stats}</div>')
    st.markdown('<div class="cards c3">' + "".join(cards) + '</div>', unsafe_allow_html=True)
    st.caption("Angka Skenario 1 (citra asli). Tidak ada satu model yang terbaik pada semua aspek.")

    st.markdown('<div class="sec">Tiga skenario galeri</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="cards c3">
  <div class="icard"><span class="tag">Skenario 1</span><h4 style="margin-top:.5rem">Citra asli</h4>
    <p>Galeri berisi 5.600 citra Training tanpa pengolahan tambahan.</p></div>
  <div class="icard"><span class="tag">Skenario 2</span><h4 style="margin-top:.5rem">Augmentasi galeri</h4>
    <p>Setiap citra galeri punya satu salinan teraugmentasi. Skor sumber diambil dari yang tertinggi di antara keduanya.</p></div>
  <div class="icard"><span class="tag">Skenario 3</span><h4 style="margin-top:.5rem">CLAHE + augmentasi galeri</h4>
    <p>CLAHE diterapkan pada citra, lalu galeri ditambah salinan teraugmentasi seperti Skenario 2.</p></div>
</div>""", unsafe_allow_html=True)


# =====================================================================
# CARI CITRA
# =====================================================================
def halaman_cari():
    """Pencarian citra (demo)."""
    st.markdown('<div class="sec" style="margin-top:0">Pengaturan pencarian</div>', unsafe_allow_html=True)
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.6, 1.2])
        model_name = c1.selectbox("Model ekstraktor fitur", meta["model_names"], index=1)
        if HAS_AUG:
            opts = ["Skenario 1: citra asli", "Skenario 2: augmentasi galeri", "Skenario 3: CLAHE + augmentasi galeri"]
        else:
            opts = ["Skenario 1: citra asli", "CLAHE tanpa augmentasi"]
        scen = c2.radio("Skenario galeri", opts, index=0)
        k = c3.slider("Jumlah hasil (K)", 1, 20, 10)

    scen_id = 1 if scen.startswith("Skenario 1") else 2 if scen.startswith("Skenario 2") else 3 if scen.startswith("Skenario 3") else 0
    use_clahe = scen_id in (0, 3)
    scen_short = {1: "Skenario 1", 2: "Skenario 2", 3: "Skenario 3", 0: "CLAHE tanpa augmentasi"}[scen_id]
    F = get_features(model_name)
    feats = F["clahe" if use_clahe else "base"]          # fitur kueri dari galeri (leave-one-out)
    # himpunan fitur galeri per skenario: skor tiap citra sumber = maksimum antar himpunan (seperti eksperimen)
    if scen_id == 2:
        sets = [F["base"], get_aug(model_name)["aug"].astype("float32")]
    elif scen_id == 3:
        sets = [F["clahe"], get_aug(model_name)["clahe_aug"].astype("float32")]
    else:
        sets = [feats]

    # ---------- masukan ----------
    st.markdown('<div class="sec">Citra kueri</div>', unsafe_allow_html=True)
    tab_up, tab_sample = st.tabs(["Unggah citra MRI", "Coba dari galeri"])
    query, true_label, exclude = None, None, None

    with tab_up:
        up = st.file_uploader("Citra MRI otak (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                st.error("Berkas tidak dapat dibaca sebagai citra.")
            else:
                query = to_rgb224(arr)

    with tab_sample:
        st.caption("Pilih citra galeri sebagai kueri. Citra itu sendiri dikeluarkan dari hasil (leave-one-out), "
                   "sehingga label aslinya dapat dipakai menghitung Precision@K.")
        g1, g2, g3 = st.columns([1, 1, 1])
        cls_pick = g1.selectbox("Kelas", classes)
        idxs = np.where(labels == classes.index(cls_pick))[0]
        pick = g2.number_input(f"Nomor citra (1–{len(idxs)})", 1, int(len(idxs)), 1)
        g3.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        if g3.button("Gunakan sebagai kueri", type="primary"):
            st.session_state["sample"] = int(idxs[pick - 1])
        if "sample" in st.session_state and query is None:
            exclude = st.session_state["sample"]
            true_label = classes[labels[exclude]]

    if query is None and exclude is None:
        st.info("Unggah citra MRI atau pilih contoh dari galeri untuk melihat hasilnya.")
        return

    # ---------- pencarian ----------
    if query is not None:
        q_show = apply_clahe(query) if use_clahe else query
        q = l2n(extract(model_name, q_show))[0]
        q_src = rgb_b64(q_show)
        q_cap = "Citra unggahan" + (" (CLAHE)" if use_clahe else "")
    else:
        q = feats[exclude]
        q_src = thumb_b64(blob, offs, exclude)
        q_cap = f"Dari galeri · kelas {true_label}"

    sims_all = np.stack([G @ q for G in sets])
    sims, which = sims_all.max(0), sims_all.argmax(0)
    if exclude is not None:
        sims[exclude] = -np.inf
    top = np.argsort(-sims, kind="stable")[:k]

    # ---------- hasil ----------
    st.markdown(f'<div class="sec">{k} citra paling mirip · {model_name} · {scen_short}</div>',
                unsafe_allow_html=True)
    left, right = st.columns([1, 4])
    left.markdown(f'<div class="qcard"><img src="{q_src}"/><div class="qcap">{q_cap}</div></div>',
                  unsafe_allow_html=True)

    cards = []
    for j, t in enumerate(top):
        cls = classes[labels[t]]
        s = float(sims[t])
        w = max(0.0, min(1.0, s)) * 100
        cards.append(
            f'<div class="rcard"><img src="{thumb_b64(blob, offs, t)}"/>'
            f'<div class="rtop"><span class="rank">#{j + 1}</span>{pill(cls)}</div>'
            f'<div class="bar"><div style="width:{w:.0f}%"></div></div>'
            f'<div class="score">cosine {s:.3f}{" · salinan augmentasi" if len(sets) == 2 and which[t] == 1 else ""}</div></div>')
    right.markdown('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    # ---------- ringkasan ----------
    st.markdown('<div class="sec">Komposisi kelas pada hasil</div>', unsafe_allow_html=True)
    got = [classes[labels[t]] for t in top]
    boxes = "".join(f'<div class="cbox">{pill(c)}&nbsp; <b>{got.count(c)}</b> dari {k}</div>' for c in classes)
    st.markdown(f'<div class="comp">{boxes}</div>', unsafe_allow_html=True)

    # ringkasan arah hasil
    cnt = {c: got.count(c) for c in classes}
    mx = max(cnt.values())
    dom = [c for c in classes if cnt[c] == mx]
    if len(dom) == 1:
        arah = f"Hasil cenderung ke kelas <b>{CLS_LABEL.get(dom[0], dom[0])}</b> ({mx} dari {k} citra)"
    else:
        arah = ("Hasil terbagi seimbang antara " + " dan ".join(f"<b>{CLS_LABEL.get(c, c)}</b>" for c in dom) +
                f" ({mx} dari {k} citra masing-masing)")
    sk = sims[top]
    extra = f"cosine tertinggi (Top-1) {sk[0]:.3f}, rata-rata {sk.mean():.3f}"
    if true_label:
        extra += f", kelas asli kueri: {CLS_LABEL.get(true_label, true_label)}"
    st.markdown(f'<div class="note" style="margin-top:.9rem">{arah}. {extra[0].upper() + extra[1:]}.</div>',
                unsafe_allow_html=True)

    if true_label:
        p_at_k = float(np.mean([g == true_label for g in got]))
        st.metric(f"Precision@{k} (relevan = kelas sama dengan kueri)", f"{p_at_k:.2f}")
    else:
        st.caption("Citra unggahan tidak punya label, jadi Precision@K tidak dihitung. "
                   "Kemiripan visual tinggi tidak berarti diagnosis yang sama.")

    st.markdown(
        '<div class="note">Tidak ada satu model yang terbaik pada semua aspek: MobileNetV2 mAP tertinggi dan '
        'tercepat, VGG16 fitur terkecil dan P@10 sedikit tertinggi, ResNet50 di tengah.</div>',
        unsafe_allow_html=True)


# =====================================================================
# HASIL PENELITIAN
# =====================================================================
SKEN_NAMA = {1: "Skenario 1: citra asli", 2: "Skenario 2: augmentasi galeri",
             3: "Skenario 3: CLAHE + augmentasi galeri"}


def halaman_hasil():
    """Hasil evaluasi penelitian (dibaca dari keluaran capsule; bukan pencarian interaktif)."""
    d = get_tabel()
    if d is None:
        st.info("Folder `hasil/` belum ada.")
        return
    st.markdown('<div class="sec" style="margin-top:0">Ringkasan tiga skenario</div>', unsafe_allow_html=True)
    st.caption("Kueri = 1.600 citra Testing, galeri = 5.600 citra Training. Relevan = label kelas sama. "
               "Pada Skenario 2 dan 3 galeri berisi citra asli + satu salinan teraugmentasi (setiap citra sumber dihitung sekali).")
    d = d.copy()
    d["Skenario"] = d["Skenario"].map(SKEN_NAMA)
    d = d[["Skenario", "Model", "P@5", "P@10", "mAP", "Top-1 hit rate", "Waktu ekstraksi (ms/citra)", "Dimensi"]]
    st.dataframe(d.round(4), hide_index=True, width="stretch")
    gp = os.path.join(HASIL, "grafik_perbandingan.png")
    if os.path.exists(gp):
        st.image(gp, caption="mAP dan waktu ekstraksi per skenario", width="stretch")

    st.markdown('<div class="sec">Contoh temu kembali per skenario</div>', unsafe_allow_html=True)
    st.caption("Satu kueri acak per kelas (sama untuk semua model dan skenario). Judul hijau = kelas sama dengan kueri, "
               "merah = berbeda, (aug) = salinan teraugmentasi.")
    a, b = st.columns(2)
    sk = a.radio("Skenario", [1, 2, 3], format_func=lambda i: SKEN_NAMA[i], horizontal=False)
    mdl = b.selectbox("Model", ["ResNet50", "MobileNetV2", "VGG16"], index=1, key="hasil_model")
    ip = os.path.join(HASIL, f"contoh_retrieval_{mdl}_skenario{sk}.png")
    if os.path.exists(ip):
        st.image(ip, width="stretch")
    st.markdown(
        ('<div class="note">Pencarian di halaman <b>Cari Citra</b> mendukung ketiga skenario.</div>' if HAS_AUG else
         '<div class="note">Pencarian di halaman <b>Cari Citra</b> memakai citra asli dan CLAHE tanpa augmentasi '
         'galeri. Skenario 2 dan 3 (dengan augmentasi) dievaluasi pada eksperimen dan ditampilkan di halaman ini.</div>'),
        unsafe_allow_html=True)


# =====================================================================
# TENTANG
# =====================================================================
def halaman_tentang():
    st.markdown('<div class="sec" style="margin-top:0">Tentang penelitian</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="cards c2">
  <div class="icard about"><h4>Judul dan tujuan</h4>
    <p><b>Temu Kembali Citra MRI Tumor Otak Menggunakan Ekstraksi Fitur Pre-trained CNN dan Cosine Similarity
    pada Dataset Brain Tumor MRI.</b></p>
    <p>Penelitian membandingkan tiga arsitektur CNN pralatih (ResNet50, MobileNetV2, VGG16) sebagai ekstraktor fitur
    untuk temu kembali citra MRI otak, pada tiga skenario galeri.</p></div>
  <div class="icard about"><h4>Metode</h4>
    <ul>
      <li>Bobot ImageNet dibekukan (<i>include_top=False</i>), Global Average Pooling, normalisasi L2, Cosine Similarity.</li>
      <li>Relevan = label kelas yang sama (glioma, meningioma, notumor, pituitary).</li>
      <li>Galeri = 5.600 citra Training, kueri = 1.600 citra Testing.</li>
      <li>Metrik: Precision@5, Precision@10, mAP, Top-1 hit rate, waktu ekstraksi, dan dimensi fitur.</li>
    </ul></div>
</div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Data</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
<div class="icard about">
  <p>Dataset utama: <a href="{KAGGLE_URL}" target="_blank">Brain Tumor MRI Dataset (Nickparvar, Kaggle)</a>, lisensi CC BY.
  Dataset ini menggabungkan citra dari <a href="{FIGSHARE_URL}" target="_blank">dataset Figshare (Cheng)</a>, SARTAJ, dan Br35H,
  sehingga dataset pendukung Figshare tidak sepenuhnya independen dari dataset utama.</p>
</div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Keterbatasan</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="warnbox">Alat ini untuk penelitian, bukan untuk diagnosis.
<ul>
  <li>Relevansi pada evaluasi adalah label kelas dataset, bukan kesesuaian klinis atau diagnosis.</li>
  <li>Dataset tidak memiliki ID pasien. Pada Training terdapat 171 citra duplikat persis, dan 20,3% citra kueri
  punya kemiripan kosinus maksimum di atas 0,99 dengan citra galeri, sehingga skor evaluasi bisa lebih optimistis.</li>
  <li>Fitur berasal dari model ImageNet beku, jadi hasil pencarian mencerminkan kemiripan visual global,
  bukan kemiripan area tumor.</li>
</ul></div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec">Tim</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
<div class="cards c3">
  <div class="icard"><h4>Fatimatus Zahroh</h4><p>Informatika, Universitas Muhammadiyah Malang</p></div>
  <div class="icard"><h4>Intan Dwi Safrida</h4><p>Informatika, Universitas Muhammadiyah Malang</p></div>
  <div class="icard"><h4>Dr. Ir. Agus Eko Minarno</h4><p>Dosen pembimbing, Universitas Muhammadiyah Malang</p></div>
</div>
<div class="note" style="margin-top:1rem">Kode dan hasil eksperimen yang dapat direproduksi tersedia di
<a href="{CAPSULE_URL}" target="_blank">Capsule Code Ocean</a> (kode berlisensi MIT, data CC BY).</div>""",
        unsafe_allow_html=True)


# ---------- navigasi (halaman sungguhan dengan URL sendiri) ----------
PAGE = {
    "beranda": st.Page(halaman_beranda, title="Beranda", url_path="beranda"),
    "cari": st.Page(halaman_cari, title="Cari Citra", url_path="cari"),
    "hasil": st.Page(halaman_hasil, title="Hasil Penelitian", url_path="hasil"),
    "tentang": st.Page(halaman_tentang, title="Tentang", url_path="tentang"),
}
ROOT = st.Page(lambda: None, title="Mulai", default=True)   # alamat "/" -> dialihkan ke /beranda
nav = st.navigation([ROOT] + list(PAGE.values()), position="hidden")
if nav.title == ROOT.title:
    st.switch_page(PAGE["beranda"])

with st.container(key="nav"):
    cols = st.columns([5.5, 1, 1.05, 1.6, 1], vertical_alignment="center")
    cols[0].markdown(
        '<div class="brand"><div class="brand-mark"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/></svg></div><div><div class="brand-name">CBIR MRI</div>'
        '<div class="brand-sub">Temu Kembali Citra MRI Tumor Otak</div></div></div>',
        unsafe_allow_html=True)
    for c, (key, label) in zip(cols[1:5], PAGES):
        with c.container(key=("navon_" if nav.title == PAGE[key].title else "navoff_") + key):
            st.page_link(PAGE[key], label=label, width="stretch")

if not os.path.exists(os.path.join(INDEX, "meta.json")):
    st.error("Folder `index/` belum ada. Jalankan capsule (`bash run`), lalu salin isi `results/app_index/` "
             "ke `index/` sebelum deploy.")
    st.stop()

meta, labels, blob, offs = get_gallery()
classes = meta["classes"]

nav.run()

st.markdown(
    f"""<div class="foot">Fatimatus Zahroh · Intan Dwi Safrida · Agus Eko Minarno — Universitas Muhammadiyah Malang ·
<a href="{CAPSULE_URL}" target="_blank">Capsule Code Ocean</a></div>""",
    unsafe_allow_html=True)