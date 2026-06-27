# P5R UI + Assets Patch — No Training

Patch ini hanya mengganti tampilan aplikasi Streamlit dan assets.

## Isi Patch

- `app.py`
- `assets/p5r_bg_red_joker.png`
- `assets/p5r_logo_take_your_heart.png`
- `assets/app.ico` jika tersedia
- `.streamlit/config.toml`

## Cara Pasang

1. Ekstrak ZIP ini.
2. Copy `app.py` ke folder utama project, lalu replace `app.py` lama.
3. Copy folder `assets` ke folder utama project.
4. Copy folder `.streamlit` ke folder utama project.
5. Jalankan aplikasi:

```bat
run_app.bat
```

atau:

```bash
streamlit run app.py
```

## Tidak Perlu Training Ulang

Tidak perlu menjalankan:

```bash
python -m src.train_model
```

Selama file berikut masih ada, aplikasi langsung memakai model lama:

- `models/best_model.pkl`
- `models/model_metadata.json`
- `dataset/cleaned_reviews.csv`
- `outputs/model_comparison.csv`
- `outputs/confusion_matrix_best.png`
