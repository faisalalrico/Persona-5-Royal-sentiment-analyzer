# Persona 5 Royal Sentiment Analyzer

![UI Preview](media/ui-preview.png)

Aplikasi **analisis sentimen review game Persona 5 Royal** berbasis Natural Language Processing.  
Project ini dibuat untuk UAS mata kuliah Pemrosesan Bahasa Alami / Natural Language Processing.

Aplikasi ini menggunakan dataset review Steam Persona 5 Royal yang sudah diberi label sentimen **positive** dan **negative**, lalu diproses menggunakan tahapan preprocessing teks, representasi **TF-IDF**, training beberapa model machine learning, evaluasi model, dan implementasi ke UI berbasis **Streamlit**.

<p align="center">
  <img src="assets/p5r_logo_take_your_heart.png" alt="Take Your Heart Logo" width="320">
</p>

---

## Fitur Utama

- Prediksi sentimen review game secara langsung.
- Input teks review dari pengguna.
- Hasil prediksi: `positive` atau `negative`.
- Confidence score jika tersedia dari model.
- Tampilan tahapan preprocessing:
  - case folding,
  - cleaning text,
  - tokenization,
  - stopword removal,
  - stemming,
  - final clean text.
- Dashboard dataset:
  - jumlah review,
  - jumlah atribut,
  - distribusi kelas,
  - preview dataset hasil preprocessing.
- Visualisasi EDA:
  - distribusi kelas,
  - histogram panjang dokumen,
  - top 20 kata paling sering muncul,
  - word cloud.
- Evaluasi model:
  - accuracy,
  - precision,
  - recall,
  - F1-score,
  - confusion matrix,
  - classification report.

---

## Topik Project

**Sentiment Analysis Review Game**

Objek penelitian project ini adalah review game **Persona 5 Royal** dari platform Steam.  
Target klasifikasi terdiri dari dua kelas:

| Label | Keterangan |
|---|---|
| `positive` | Review bernada positif |
| `negative` | Review bernada negatif |

---

## Model Machine Learning

Project ini membandingkan beberapa model klasifikasi teks:

| Model | Keterangan |
|---|---|
| Multinomial Naive Bayes | Baseline model untuk klasifikasi teks |
| Logistic Regression | Model linear untuk klasifikasi sentimen |
| Support Vector Machine | Model pembanding dengan performa kuat untuk text classification |

Model terbaik dari hasil training sebelumnya:

| Model | Accuracy | Precision Weighted | Recall Weighted | F1 Weighted |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.852041 | 0.855035 | 0.852041 | 0.851728 |
| Support Vector Machine | 0.841837 | 0.844744 | 0.841837 | 0.841503 |
| Logistic Regression | 0.816327 | 0.816854 | 0.816327 | 0.816250 |

Berdasarkan hasil evaluasi, model terbaik adalah **Multinomial Naive Bayes**.

---

## Struktur Folder

```text
UAS_NLP_Persona5Royal_Sentiment/
│
├── app.py
├── requirements.txt
├── setup_venv.bat
├── run_train.bat
├── run_app.bat
├── README.md
├── .gitignore
│
├── assets/
│   ├── app.ico
│   ├── p5r_bg_red_joker.png
│   └── p5r_logo_take_your_heart.png
│
├── media/
│   ├── ui-preview.png
│   └── logo-take-your-heart.png
│
├── dataset/
│   ├── persona5_royal_steam_sentiment_balanced_minimal.csv
│   ├── persona5_royal_steam_sentiment_balanced_full.csv
│   └── cleaned_reviews.csv
│
├── models/
│   ├── best_model.pkl
│   └── model_metadata.json
│
├── outputs/
│   ├── class_distribution.png
│   ├── document_length_histogram.png
│   ├── top20_words.png
│   ├── wordcloud.png
│   ├── confusion_matrix_best.png
│   ├── model_comparison.csv
│   └── preprocessing_examples.csv
│
└── src/
    ├── __init__.py
    ├── preprocessing.py
    └── train_model.py
```

---

## Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/username/persona5-royal-sentiment-analyzer.git
cd persona5-royal-sentiment-analyzer
```

Ganti `username` dan nama repository sesuai akun GitHub Anda.

### 2. Buat Virtual Environment

Untuk Windows, bisa langsung jalankan:

```bat
setup_venv.bat
```

Atau secara manual:

```bash
python -m venv venv
```

Aktifkan virtual environment:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Menjalankan Aplikasi

Jalankan aplikasi Streamlit:

```bash
streamlit run app.py
```

Atau di Windows:

```bat
run_app.bat
```

Aplikasi akan terbuka di browser melalui alamat lokal Streamlit.

---

## Training Ulang Model

Jika ingin melatih ulang model:

```bash
python -m src.train_model
```

Atau di Windows:

```bat
run_train.bat
```

Setelah training selesai, model terbaik akan disimpan ke:

```text
models/best_model.pkl
```

Metadata model akan disimpan ke:

```text
models/model_metadata.json
```

---

## Alur Sistem

```text
Dataset Review
      ↓
EDA Teks
      ↓
Preprocessing
      ↓
TF-IDF Vectorization
      ↓
Training Model
      ↓
Evaluasi Model
      ↓
Simpan Model Terbaik
      ↓
Aplikasi Streamlit
      ↓
Prediksi Sentimen Review
```

---

## Tahapan Preprocessing

Tahapan preprocessing teks yang digunakan:

1. **Case Folding**  
   Mengubah seluruh teks menjadi huruf kecil.

2. **Cleaning Text**  
   Menghapus URL, tanda baca, angka, karakter khusus, dan simbol yang tidak relevan.

3. **Tokenization**  
   Memecah teks menjadi token/kata.

4. **Stopword Removal**  
   Menghapus kata umum yang tidak terlalu berpengaruh terhadap sentimen.

5. **Stemming**  
   Mengubah kata ke bentuk dasar.

6. **TF-IDF**  
   Mengubah teks menjadi representasi numerik untuk digunakan oleh model machine learning.

---

## Tampilan Aplikasi

![UI Preview](media/ui-preview.png)

UI aplikasi dibuat dengan gaya visual merah, hitam, putih, panel tajam, dan elemen yang terinspirasi dari nuansa Persona 5 Royal.

---

## Teknologi yang Digunakan

- Python
- Streamlit
- Pandas
- Scikit-learn
- NLTK
- Joblib
- Matplotlib
- WordCloud

---

## Catatan

Project ini dibuat untuk kebutuhan akademik sebagai project UAS NLP.  
Tema visual aplikasi terinspirasi dari Persona 5 Royal. Semua aset visual yang digunakan pada repository ini sebaiknya hanya digunakan untuk kebutuhan pembelajaran, portofolio akademik, dan non-komersial.

---

## Author

**Faisal Alrico**  
Project UAS Natural Language Processing  
Sentiment Analysis Review Game Persona 5 Royal
