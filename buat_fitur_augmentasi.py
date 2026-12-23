"""Membuat fitur galeri teraugmentasi untuk demo Streamlit (Skenario 2 dan 3).

Menghasilkan index/aug_ResNet50.npz, aug_MobileNetV2.npz, aug_VGG16.npz (himpunan `aug` dan `clahe_aug`).
Preprocessing, augmentasi (seed [42, indeks galeri]), bobot ImageNet, dan normalisasi sama dengan eksperimen di capsule.

Pemakaian (dari folder streamlit_app):
    pip install tensorflow opencv-python-headless numpy tqdm
    python buat_fitur_augmentasi.py --data Dataset_MRI.zip

--data  : Dataset_MRI.zip, atau folder yang berisi Training/ dan Testing/ (atau folder Training itu sendiri)
--index : folder tujuan (bawaan: ./index, tempat meta.json dan galeri.npz berada)
Kira-kira 10-30 menit di CPU. Model yang berkasnya sudah ada dilewati (hapus berkasnya untuk membuat ulang).
"""
import argparse, os, sys, zipfile, tempfile, gc, time
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

SEED, IMG_SIZE, BATCH = 42, 224, 64
AUG = dict(rot=10.0, shift=0.05, p_flip=0.5)
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)
MODEL_NAMES = ["ResNet50", "MobileNetV2", "VGG16"]
EXT = (".jpg", ".jpeg", ".png")
HERE = os.path.dirname(os.path.abspath(__file__))
# "none" hanya untuk uji kode tanpa internet; eksperimen sebenarnya memakai imagenet
WEIGHTS = None if os.environ.get("AUG_WEIGHTS", "imagenet").lower() == "none" else "imagenet"


def find_split(root, name):
    for dp, dn, _ in os.walk(root):
        for d in dn:
            if d.lower() == name.lower():
                return os.path.join(dp, d)
    return None


def locate_training(data):
    if os.path.isfile(data) and data.lower().endswith(".zip"):
        dest = os.path.join(tempfile.gettempdir(), "cbir_dataset_mri")
        if find_split(dest, "Training") is None:
            print("Ekstrak", data, "->", dest)
            with zipfile.ZipFile(data) as f:
                f.extractall(dest)
        data = dest
    if os.path.basename(os.path.normpath(data)).lower() == "training":
        return data
    t = find_split(data, "Training")
    if t is None:
        sys.exit(f"Folder Training tidak ditemukan di {data}")
    return t


def list_images(train_dir):
    rows = []
    for c in sorted(os.listdir(train_dir)):
        cd = os.path.join(train_dir, c)
        if not os.path.isdir(cd):
            continue
        for f in sorted(os.listdir(cd)):
            if f.lower().endswith(EXT):
                rows.append((os.path.join(cd, f), c.lower()))
    return rows


def load_rgb224(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def augment_image(img, rng):
    h, w = img.shape[:2]
    angle = rng.uniform(-AUG["rot"], AUG["rot"])
    tx = rng.uniform(-AUG["shift"], AUG["shift"]) * w
    ty = rng.uniform(-AUG["shift"], AUG["shift"]) * h
    flip = rng.random() < AUG["p_flip"]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 2] += tx; M[1, 2] += ty
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if flip:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def l2n(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Dataset_MRI.zip atau folder dataset")
    ap.add_argument("--index", default=os.path.join(HERE, "index"), help="folder index aplikasi (bawaan: ./index)")
    ap.add_argument("--no-check", action="store_true", help="lewati pemeriksaan terhadap indeks yang ada")
    args = ap.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    S = {"ResNet50": (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input, 2048),
         "MobileNetV2": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input, 1280),
         "VGG16": (tf.keras.applications.VGG16, tf.keras.applications.vgg16.preprocess_input, 512)}

    def build_model(name):
        ctor, pre, dim = S[name]
        if WEIGHTS is None:
            tf.keras.utils.set_random_seed(0)
        m = ctor(weights=WEIGHTS, include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3))
        m.trainable = False
        assert m.output_shape[-1] == dim
        return m, pre

    def extract(model, pre, base, use_clahe, use_aug, n=None, desc=""):
        stop = len(base) if n is None else min(n, len(base))
        out = []
        for s in tqdm(range(0, stop, BATCH), desc=desc, leave=False):
            proc = []
            for j, im in enumerate(base[s:min(s + BATCH, stop)]):
                if use_clahe: im = apply_clahe(im)
                if use_aug:   im = augment_image(im, np.random.default_rng([SEED, s + j]))
                proc.append(im)
            out.append(np.asarray(model.predict_on_batch(pre(np.stack(proc).astype("float32"))), dtype="float32"))
        return np.concatenate(out)

    os.makedirs(args.index, exist_ok=True)
    print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU") or "tidak ada (CPU)", "| bobot:", WEIGHTS)
    todo = [n for n in MODEL_NAMES if not os.path.exists(os.path.join(args.index, f"aug_{n}.npz"))]
    if not todo:
        print("Ketiga berkas aug_*.npz sudah ada di", args.index, "(hapus untuk membuat ulang). Selesai.")
        return

    train_dir = locate_training(args.data)
    rows = list_images(train_dir)
    classes = sorted({c for _, c in rows})
    print("Training:", train_dir, "|", len(rows), "citra |", {c: sum(1 for _, x in rows if x == c) for c in classes})
    with ThreadPoolExecutor(8) as ex:
        arrs = list(tqdm(ex.map(load_rgb224, [p for p, _ in rows]), total=len(rows), desc="baca citra"))
    bad = sum(a is None for a in arrs)
    if bad:
        sys.exit(f"{bad} citra gagal dibaca; urutan indeks akan bergeser. Hentikan dan periksa dataset.")
    X = np.stack(arrs); del arrs
    y = np.array([classes.index(c) for _, c in rows])
    if len(X) != 5600:
        print(f"PERINGATAN: jumlah citra Training = {len(X)} (seharusnya 5.600).")

    # pemeriksaan terhadap indeks yang sudah ada (label galeri dan fitur asli MobileNetV2)
    gpath, mpath = os.path.join(args.index, "galeri.npz"), os.path.join(args.index, "MobileNetV2.npz")
    if not args.no_check and os.path.exists(gpath) and os.path.exists(mpath):
        g, z = np.load(gpath), np.load(mpath)
        if len(g["labels"]) != len(y) or not (g["labels"].astype(int) == y).all():
            sys.exit("GAGAL: urutan/label galeri berbeda dari indeks yang ada. Pastikan memakai Dataset_MRI yang sama.")
        m, p = build_model("MobileNetV2")
        cos = (l2n(extract(m, p, X, False, False, n=256, desc="periksa")) * z["base"][:256].astype("float32")).sum(1)
        print(f"Pemeriksaan: label identik; cosine fitur asli vs indeks min {cos.min():.4f}, rata-rata {cos.mean():.4f}")
        if WEIGHTS is not None and cos.min() < 0.99:
            sys.exit("GAGAL: fitur tidak cocok dengan indeks (periksa bobot ImageNet / dataset).")
        del m; tf.keras.backend.clear_session(); gc.collect()
    else:
        print("Pemeriksaan terhadap indeks dilewati (indeks lama tidak ditemukan atau --no-check).")

    for name in todo:
        t0 = time.time()
        model, pre = build_model(name)
        model.predict_on_batch(np.zeros((BATCH, IMG_SIZE, IMG_SIZE, 3), "float32"))   # pemanasan
        aug = l2n(extract(model, pre, X, False, True, desc=f"{name} aug")).astype("float16")
        caug = l2n(extract(model, pre, X, True, True, desc=f"{name} clahe+aug")).astype("float16")
        tmp = os.path.join(args.index, f"aug_{name}.tmp.npz")
        np.savez_compressed(tmp, aug=aug, clahe_aug=caug)
        os.replace(tmp, os.path.join(args.index, f"aug_{name}.npz"))
        print(f"{name}: tersimpan aug {aug.shape}, clahe_aug {caug.shape} ({(time.time() - t0) / 60:.1f} menit)")
        del model; tf.keras.backend.clear_session(); gc.collect()
    print("Selesai. Berkas ada di", args.index, "-> unggah ke folder index/ repositori GitHub.")


if __name__ == "__main__":
    main()