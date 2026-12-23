import os, json, base64
import numpy as np
import cv2
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "index")
IMG = 224
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)

st.set_page_config(page_title="CBIR MRI Tumor Otak", layout="wide")

# warna kelas pada lencana hasil
CAPSULE_URL = "https://codeocean.com/capsule/0040510/tree/v1"
CLS_COLOR = {"glioma": "#C0563B", "meningioma": "#0E7490", "notumor": "#6B7280", "pituitary": "#8A5FB0"}

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 100%; padding: 1.4rem 3rem 2rem 3rem;}
@media (max-width: 700px) {.block-container {padding: 1rem 1rem 2rem 1rem;}}
.hero {padding: 2.2rem 2rem; border-radius: 18px; background: linear-gradient(135deg, #0F172A 0%, #1E40AF 100%);
       color: #fff; margin-bottom: 1.4rem;}
.hero h1 {font-size: 2rem; line-height: 1.2; margin: 0 0 .5rem 0; color: #fff; font-weight: 700;}
.hero p {margin: 0; font-size: 1.02rem; color: #DBE6F7; max-width: 760px;}
.chips {margin-top: 1rem;}
.chip {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
       border-radius: 999px; padding: .2rem .75rem; font-size: .8rem; margin-right: .4rem; color: #fff;}
.sec {font-size: 1.15rem; font-weight: 700; color: #0F172A; margin: 1.2rem 0 .6rem 0;}
.qcard {border: 1px solid #DCE3EE; border-radius: 14px; padding: .8rem; background: #fff; text-align: center;}
.qcard img {width: 100%; border-radius: 10px; display: block;}
.qcap {margin-top: .5rem; font-size: .85rem; color: #55637A;}
.grid {display: grid; grid-template-columns: repeat(5, 1fr); gap: .8rem;}
@media (max-width: 900px) {.grid {grid-template-columns: repeat(3, 1fr);}}
@media (max-width: 560px) {.grid {grid-template-columns: repeat(2, 1fr);}}
.rcard {border: 1px solid #DCE3EE; border-radius: 14px; padding: .55rem; background: #fff;
        box-shadow: 0 1px 2px rgba(15,23,42,.07);}
.rcard img {width: 100%; border-radius: 9px; display: block;}
.rtop {display: flex; justify-content: space-between; align-items: center; margin: .45rem 0 .3rem 0;}
.rank {font-weight: 700; color: #0F172A; font-size: .9rem;}
.pill {color: #fff; border-radius: 999px; padding: .1rem .55rem; font-size: .72rem; font-weight: 600;}
.bar {height: 6px; background: #E3E9F3; border-radius: 999px; overflow: hidden;}
.bar > div {height: 100%; background: #2563EB;}
.score {font-size: .78rem; color: #55637A; margin-top: .25rem;}
.comp {display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .2rem;}
.cbox {border: 1px solid #DCE3EE; border-radius: 12px; padding: .5rem .9rem; background: #F6F8FC; font-size: .9rem;}
.cbox b {font-size: 1.15rem; color: #0F172A;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid #DCE3EE; border-radius: 14px;
        background: #fff; margin-bottom: 1.2rem; overflow: hidden;}
.stat {padding: .9rem 1.2rem; border-right: 1px solid #DCE3EE;}
.stat:last-child {border-right: none;}
.stat b {display: block; font-size: 1.7rem; color: #1E40AF; line-height: 1.2;}
.stat span {font-family: ui-monospace, Consolas, monospace; font-size: .72rem; letter-spacing: .06em;
            text-transform: uppercase; color: #55637A;}
@media (max-width: 700px) {.stats {grid-template-columns: repeat(2, 1fr);} .stat {border-bottom: 1px solid #DCE3EE;}}
.foot {margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #DCE3EE; text-align: left;
       font-size: .85rem; color: #55637A;}
.foot a {color: #2563EB; text-decoration: none; font-weight: 600;}
.foot a:hover {text-decoration: underline;}
.note {border-left: 4px solid #2563EB; background: #F1F5FB; padding: .7rem 1rem; border-radius: 6px;
       font-size: .88rem; color: #2B3A52; margin-top: 1.4rem;}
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


# ---------- header ----------
st.markdown(
    """
<div class="hero">
  <h1>Temu Kembali Citra MRI Tumor Otak</h1>
  <p>Unggah citra MRI otak dan temukan citra yang paling mirip di galeri 5.600 citra, memakai fitur CNN
  pralatih ImageNet dan Cosine Similarity.</p>
  <div class="chips"><span class="chip">ResNet50</span><span class="chip">MobileNetV2</span>
  <span class="chip">VGG16</span><span class="chip">Cosine Similarity</span><span class="chip">Brain Tumor MRI</span></div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="stats">
  <div class="stat"><b>5.600</b><span>citra galeri (Training)</span></div>
  <div class="stat"><b>1.600</b><span>citra kueri (Testing)</span></div>
  <div class="stat"><b>3</b><span>model CNN pralatih</span></div>
  <div class="stat"><b>3</b><span>skenario galeri</span></div>
</div>
""",
    unsafe_allow_html=True,
)

if not os.path.exists(os.path.join(INDEX, "meta.json")):
    st.error("Folder `index/` belum ada. Jalankan capsule (`bash run`), lalu salin isi `results/app_index/` "
             "ke `index/` sebelum deploy.")
    st.stop()

meta, labels, blob, offs = get_gallery()
classes = meta["classes"]

def halaman_cari():
    """Pencarian citra (demo)."""
    # ---------- pengaturan ----------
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


HASIL = os.path.join(HERE, "hasil")
SKEN_NAMA = {1: "Skenario 1: citra asli", 2: "Skenario 2: augmentasi galeri",
             3: "Skenario 3: CLAHE + augmentasi galeri"}


def halaman_hasil():
    """Hasil evaluasi penelitian (dibaca dari keluaran capsule; bukan pencarian interaktif)."""
    import pandas as pd
    p = os.path.join(HASIL, "tabel_B_ringkasan_efisiensi.csv")
    if not os.path.exists(p):
        st.info("Folder `hasil/` belum ada.")
        return
    st.markdown('<div class="sec">Ringkasan tiga skenario</div>', unsafe_allow_html=True)
    st.caption("Kueri = 1.600 citra Testing, galeri = 5.600 citra Training. Relevan = label kelas sama. "
               "Pada Skenario 2 dan 3 galeri berisi citra asli + satu salinan teraugmentasi (setiap citra sumber dihitung sekali).")
    d = pd.read_csv(p)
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
        ('<div class="note">Pencarian di tab <b>Cari citra</b> mendukung ketiga skenario.</div>' if HAS_AUG else
         '<div class="note">Pencarian di tab <b>Cari citra</b> memakai citra asli dan CLAHE tanpa augmentasi '
         'galeri. Skenario 2 dan 3 (dengan augmentasi) dievaluasi pada eksperimen dan ditampilkan di tab ini.</div>'),
        unsafe_allow_html=True)


tab_cari, tab_hasil = st.tabs(["Cari citra", "Hasil penelitian (3 skenario)"])
with tab_cari:
    halaman_cari()
with tab_hasil:
    halaman_hasil()

st.markdown(
    f"""<div class="foot">Fatimatus Zahroh · Intan Dwi Safrida · Agus Eko Minarno — Universitas Muhammadiyah Malang ·
<a href="{CAPSULE_URL}" target="_blank">Capsule Code Ocean</a></div>""",
    unsafe_allow_html=True)