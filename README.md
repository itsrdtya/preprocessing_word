# HateSense — Indonesian Hate Speech and Abusive Language Detection

HateSense adalah aplikasi berbasis Machine Learning untuk mengklasifikasikan teks berbahasa Indonesia ke dalam empat kategori: Non-Hate Speech Non-Abusive, Hate Speech, Abusive Non-Hate Speech, dan Abusive Hate Speech.

Proyek ini menggunakan Natural Language Processing (NLP), ekstraksi fitur teks, fitur kamus abusive, dan algoritma Logistic Regression.

## 1. Project Overview

HateSense dikembangkan untuk membantu mengidentifikasi ujaran kebencian (*hate speech*) dan bahasa abusive dalam teks berbahasa Indonesia.

| Label | Keterangan |
|---|---|
| `NON_HS_NON_ABUSIVE` | Teks bukan Hate Speech dan bukan Abusive |
| `HS` | Teks mengandung Hate Speech tanpa Abusive |
| `ABUSIVE` | Teks mengandung Abusive tanpa Hate Speech |
| `HS_AND_ABUSIVE` | Teks mengandung Hate Speech dan Abusive |

Deteksi kata abusive menggunakan kamus juga ditampilkan sebagai informasi tambahan yang terpisah dari hasil klasifikasi model.

## 2. Dataset Source and Attribution

Dataset utama berasal dari penelitian:

**Ibrohim, M. O., & Budi, I. (2019).** *Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter.*

- Repository dataset asli: https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection
- Publikasi: https://aclanthology.org/W19-3506/
- Lisensi sumber: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), sebagaimana dicantumkan pada sumber dataset.

Dataset asli merupakan karya peneliti tersebut. HateSense menggunakan dataset sebagai sumber data dan melakukan pengolahan lebih lanjut untuk kebutuhan eksperimen klasifikasi empat kelas. HateSense tidak mengklaim kepemilikan atas dataset asli.

Penggunaan dan pendistribusian dataset maupun hasil adaptasinya harus mengikuti ketentuan lisensi sumber, termasuk atribusi, penggunaan nonkomersial, dan ketentuan ShareAlike. Periksa kembali ketentuan lisensi pada repository sumber sebelum mendistribusikan salinan dataset.

## 3. Dataset Processing

Dataset awal berisi 13.169 baris. Setelah pembersihan, penanganan duplikasi, dan pengeluaran kelompok teks dengan konflik label, diperoleh 13.014 data untuk eksperimen utama.

Transformasi label dilakukan berdasarkan kombinasi dua label asli, yaitu `HS` dan `Abusive`.

| HS | Abusive | Class |
|---|---|---|
| 0 | 0 | `NON_HS_NON_ABUSIVE` |
| 1 | 0 | `HS` |
| 0 | 1 | `ABUSIVE` |
| 1 | 1 | `HS_AND_ABUSIVE` |

### Dataset Distribution

| Class | Total |
|---|---:|
| `NON_HS_NON_ABUSIVE` | 5,777 |
| `HS_AND_ABUSIVE` | 3,247 |
| `HS` | 2,249 |
| `ABUSIVE` | 1,741 |
| **Total** | **13,014** |

### Data Splitting

Dataset dibagi menggunakan stratified splitting dengan rasio 70:15:15 dan `random_state=42`.

| Dataset | Jumlah |
|---|---:|
| Training | 9,109 |
| Validation | 1,952 |
| Testing | 1,953 |
| **Total** | **13,014** |

Data testing tidak digunakan untuk pemilihan model. Pemilihan model dilakukan berdasarkan hasil evaluasi validation set.

## 4. Text Preprocessing

Preprocessing dilakukan menggunakan modul yang sama untuk proses training dan prediksi aplikasi.

Tahapan preprocessing meliputi:
- Case folding.
- Penghapusan URL dan username.
- Penghapusan karakter yang tidak diperlukan.
- Normalisasi kata tidak baku menggunakan kamus normalisasi.
- Stopword removal dengan mempertahankan kata negasi.
- Stemming menggunakan Sastrawi.

Kata negasi seperti `tidak`, `bukan`, `jangan`, `belum`, dan `tanpa` dipertahankan untuk menjaga makna kalimat.

## 5. Feature Engineering

Eksperimen feature engineering dilakukan dengan beberapa representasi teks:
1. TF-IDF Word.
2. TF-IDF Character.
3. TF-IDF Word + Character.
4. Bag of Words (BoW).
5. Binary Bag of Words.

Selain itu, dilakukan eksperimen penambahan fitur kamus abusive sebagai fitur biner yang menunjukkan keberadaan kata abusive dalam teks. Kombinasi fitur tersebut menghasilkan sepuluh variasi eksperimen.

## 6. Model Training

Lima algoritma klasifikasi dibandingkan dalam eksperimen utama:
- Multinomial Naive Bayes.
- Complement Naive Bayes.
- Logistic Regression.
- Linear Support Vector Classifier (LinearSVC).
- Random Forest.

Pemilihan model terbaik dilakukan berdasarkan nilai validation Macro F1-Score.

### Final Model

| Component | Configuration |
|---|---|
| Feature | Binary BoW + Dictionary |
| Classifier | Logistic Regression |
| Dictionary Feature | Binary |
| Selection Metric | Validation Macro F1-Score |

Eksperimen FastText dan Word2Vec dilakukan sebagai eksperimen embedding tambahan. IndoBERT tidak digunakan dalam model final.

## 7. Model Evaluation

Model final dievaluasi menggunakan test set yang tidak digunakan selama pemilihan model.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 80.90% |
| Macro Precision | 77.62% |
| Macro Recall | 78.75% |
| Macro F1-Score | 78.11% |

### Class-wise F1-Score

| Class | F1-Score |
|---|---:|
| `ABUSIVE` | 68.60% |
| `HS` | 78.66% |
| `HS_AND_ABUSIVE` | 77.60% |
| `NON_HS_NON_ABUSIVE` | 87.58% |

Hasil evaluasi menunjukkan performa yang berbeda pada setiap kelas. Kelas `ABUSIVE` memiliki nilai F1-Score terendah sehingga masih memerlukan perhatian dalam pengembangan berikutnya.

## 8. Project Structure

HateSense/
├── README.md
├── .gitignore
├── backend/
│   ├── app.py
│   ├── dictionary.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── requirements.txt
│   ├── dictionaries/
│   │   ├── abusive_hatesense_139.csv
│   │   └── kamus_alay.csv
│   └── models/
│       └── hatesense_model.joblib
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── machine_learning/
│   ├── 01_data_preparation.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_embeddings.ipynb
│   ├── 06_final_evaluation_export.ipynb
│   ├── data_bersih.csv
│   ├── data_konflik_label.csv
│   └── requirements.txt
├── data/
│   ├── raw/
│   │   └── re_dataset.csv
│   ├── processed/
│   │   ├── label_conflicts.csv
│   │   ├── train.csv
│   │   ├── train_clean.csv
│   │   ├── valid.csv
│   │   ├── validation.csv
│   │   ├── valid_clean.csv
│   │   ├── test.csv
│   │   └── test_clean.csv
│   ├── embedding_comparison_validation.csv
│   ├── model_comparison_validation.csv
│   ├── final_test_classification_report.csv
│   ├── final_test_confusion_matrix.csv
│   ├── final_test_metrics.csv
│   └── final_test_metrics.json
└── tests/
    ├── test_api.py
    ├── test_model.py
    └── test_preprocessing.py
```

Catatan: sesuaikan daftar struktur di atas dengan file yang benar-benar disimpan dalam repository. File hasil evaluasi saat ini berada di `data/` pada struktur lokal yang sebelumnya diperiksa; pindahkan ke `data/results/` atau sesuaikan struktur dokumentasi sebelum commit.

## 9. Installation and Setup

### Requirements
- Python 3.12
- Git
- Visual Studio Code (direkomendasikan)

### Clone Repository

```bash
git clone https://github.com/itsrdtya/preprocessing_word.git
cd preprocessing_word
```

### Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Backend Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

Untuk menjalankan notebook Machine Learning, instal juga:

```powershell
pip install -r machine_learning/requirements.txt
```

## 10. Running the Application

Jalankan backend Flask dari root project:

```powershell
python backend/app.py
```

Buka aplikasi melalui browser:

http://127.0.0.1:5000

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Menampilkan halaman aplikasi |
| GET | `/health` | Memeriksa status backend dan model |
| POST | `/predict` | Melakukan klasifikasi teks |

Contoh request:

```json
{
  "text": "Contoh teks yang akan dianalisis"
}
```

## 11. Running Tests

Jalankan pengujian dari root project:

```powershell
pytest -q
```

Pengujian mencakup preprocessing, pemuatan model, dan API.

## 12. Limitations

HateSense masih memiliki beberapa keterbatasan:
- Model bergantung pada kualitas dan konsistensi anotasi dataset.
- Penggunaan kamus abusive memiliki keterbatasan dalam mengenali konteks kata.
- Model masih dapat mengalami kesulitan membedakan penghinaan individual dengan ujaran kebencian terhadap kelompok.
- Kata kasar tidak selalu menunjukkan hate speech, dan hate speech tidak selalu menggunakan kata kasar.
- Hasil klasifikasi merupakan prediksi model dan tidak menggantikan penilaian manusia terhadap konteks suatu pernyataan.

Pengembangan selanjutnya dapat difokuskan pada peningkatan kualitas anotasi, perluasan kamus, serta penggunaan model yang lebih mampu memahami konteks bahasa.

## 13. Citation

Jika menggunakan dataset asli, cantumkan sitasi publikasi berikut:

Ibrohim, M. O., & Budi, I. (2019). Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter. In *Proceedings of the Third Workshop on Abusive Language Online* (pp. 46–57). Association for Computational Linguistics.

https://doi.org/10.18653/v1/W19-3506

## 14. Project Status

HateSense saat ini dikembangkan sebagai aplikasi web lokal menggunakan Flask, HTML, CSS, JavaScript, dan model Machine Learning yang telah dilatih.

Deployment ke platform hosting publik merupakan tahap pengembangan selanjutnya.

---

**Developed as an academic Machine Learning project.**
