# Demo CBIR MRI Tumor Otak (Streamlit)

Aplikasi demo temu kembali citra MRI tumor otak: ResNet50 / MobileNetV2 / VGG16 pralatih ImageNet (beku) + Cosine Similarity.
Galeri = 5.600 citra Training dataset Brain Tumor MRI (Nickparvar). Hasil adalah citra yang paling mirip secara visual,
**bukan diagnosis medis**.

Isi folder: `app.py`, `requirements.txt`, `index/` (fitur galeri, label, thumbnail; dibuat oleh capsule Code Ocean, tahap `appindex`).

Jalankan lokal: `pip install -r requirements.txt && streamlit run app.py`
Deploy: Streamlit Community Cloud, berkas utama `app.py`.

## Skenario 2 dan 3 pada pencarian (opsional)
Pencarian interaktif Skenario 2 (augmentasi galeri) dan Skenario 3 (CLAHE + augmentasi galeri) memakai fitur salinan teraugmentasi galeri,
yang dibuat sekali dengan skrip `buat_fitur_augmentasi.py` (atau notebook Colab `Fitur_Augmentasi_Demo_Streamlit.ipynb`).

```
pip install tensorflow opencv-python-headless numpy tqdm
python buat_fitur_augmentasi.py --data Dataset_MRI.zip
```


