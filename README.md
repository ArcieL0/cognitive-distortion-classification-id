# Klasifikasi Distorsi Kognitif pada Teks Bahasa Indonesia

Perbandingan tiga generasi model klasifikasi teks, yaitu **SVM (TF-IDF)**, **BiLSTM (FastText)**, dan **IndoBERT**, untuk mengenali **12 kelas distorsi kognitif** pada teks Bahasa Indonesia. Seluruh model dievaluasi pada korpus yang sama dengan **5-fold stratified cross-validation**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-HuggingFace-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

---

## Latar Belakang

Distorsi kognitif adalah pola pikir keliru yang berkaitan dengan depresi, kecemasan, dan PTSD. Deteksi otomatis dari teks berpotensi membantu skrining awal kesehatan mental (SDG 3: *Good Health and Well-being*), tetapi penelitian untuk Bahasa Indonesia masih terbatas, dan belum ada perbandingan lintas generasi model pada satu korpus yang sama. Proyek ini mengisi celah tersebut.

## Dataset

- **Sumber**: [Cognitive Distortion Dataset for Text Classification in Bahasa Indonesia](https://data.mendeley.com/datasets/k84bkv8dkt/4) (Suputra dkk., Universitas Udayana, 2025)
- **Ukuran**: 4.992 kalimat, dianotasi oleh dua psikolog
- **Setelah pembersihan**: 4.932 sampel (60 baris duplikat dengan label bertentangan dihapus seluruhnya)
- **Kelas**: 12 (1 kelas kontrol *No Distortion* + 11 jenis distorsi), distribusi sangat tidak seimbang

| Kelas | Jumlah |
|---|:--:|
| No Distortion | 2.206 |
| Labeling | 388 |
| Mind Reading | 385 |
| Should statement | 371 |
| Personalization and Blame | 283 |
| Discounting the positives | 241 |
| Overgeneralization | 214 |
| All-or-nothing | 200 |
| Mental filter | 200 |
| Emotional Reasoning | 196 |
| Magnification or Minimization | 188 |
| Fortune-telling | 60 |

> Dataset tidak disertakan di repo ini. Unduh dari tautan Mendeley di atas dan sesuaikan path pada notebook.

## Metodologi

| | SVM | BiLSTM | IndoBERT |
|---|---|---|---|
| **Input** | Teks hasil prapemrosesan | Teks hasil prapemrosesan | Teks asli (tanpa prapemrosesan manual) |
| **Fitur** | TF-IDF (maks. 5.000 fitur, unigram + bigram) | Tokenizer Keras + FastText 300d (`MAX_LEN=35`) | Tokenizer WordPiece (`max_length=128`) |
| **Model** | `SVC` kernel linear, `C=1.0`, `class_weight='balanced'` | Embedding → BiLSTM(64) → Dropout(0.3) → GlobalMaxPool → Dense(64) → Dropout(0.3) → Softmax(12) | `indobenchmark/indobert-base-p2` + lapisan klasifikasi |
| **Training** | - | Adam, early stopping (patience 5), maks. 30 epoch, batch 32 | 3 epoch, batch 32, LR 3e-5, warmup 100 steps, weight decay 0,01 |

**Prapemrosesan (SVM dan BiLSTM)**: pembersihan karakter non-alfabet, *lowercase*, *stopword removal* (Sastrawi) yang **dimodifikasi** agar kata penentu distorsi tetap dipertahankan (negasi, pembatas, penanda frekuensi, penguat skala), lalu *stemming*.

**Evaluasi**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Untuk BiLSTM dan IndoBERT, 10% data latih setiap fold dipisahkan sebagai *validation set*. Metrik utama adalah **Macro F1** (karena kelas tidak seimbang), ditambah Accuracy, Precision, Recall, dan *confusion matrix*.

## Hasil

Rata-rata 5-fold:

| Model | Accuracy | Precision (Macro) | Recall (Macro) | **F1 (Macro)** | Waktu (detik) |
|---|:--:|:--:|:--:|:--:|:--:|
| SVM + TF-IDF | 54,20% | 47,98% | 58,59% | 51,89% | 8,59 |
| BiLSTM + FastText | 55,43% | 45,99% | 37,70% | 39,36% | 29,17 |
| **IndoBERT** | **86,21%** | **79,30%** | **73,84%** | **74,62%** | 157,82 |

### Temuan Utama

- **IndoBERT unggul jauh**: F1 Macro lebih tinggi ±22,7 poin dari SVM dan ±35,3 poin dari BiLSTM, dengan performa stabil antar fold. Representasi kontekstual dua arah lebih peka terhadap nuansa antar jenis distorsi dibanding TF-IDF maupun embedding statis.
- **Accuracy bisa menyesatkan**: BiLSTM sedikit lebih akurat dari SVM, tetapi F1 Macro-nya jauh lebih rendah karena model condong ke kelas mayoritas (*No Distortion*).
- **Trade-off akurasi vs komputasi**: IndoBERT ±18× lebih lama dilatih daripada SVM.
- **Kesalahan umum pada ketiga model**: kelas *No Distortion* tertukar dengan *Should statement*, *Labeling*, dan *Personalization and Blame*, kemungkinan karena kalimat netral dan distorsi ringan memiliki kosakata yang mirip.
- **Kelas minoritas**: *Fortune-telling* (60 sampel) sangat sulit dikenali oleh semua model. BiLSTM tidak pernah menebaknya dengan benar, dan IndoBERT hanya berhasil 0 sampai 4 sampel per fold.

## Analisis per Model

### 1. SVM (Linear Kernel + TF-IDF)

| Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Waktu (detik) |
|:--:|:--:|:--:|:--:|:--:|
| 54,20% | 47,98% | 58,59% | 51,89% | 8,59 |

- **Stabil tapi rendah**: Accuracy 52,9%–54,8% dan F1 Macro 51,3%–52,3% antar fold.
- **Recall lebih tinggi dari precision** (58,59% vs 47,98%): model sensitif mendeteksi kelas distorsi, tetapi banyak *false positive*. Sejalan dengan pola error utamanya, yaitu data *No Distortion* sering diprediksi sebagai kelas distorsi.
- **Kesalahan dominan**: *No Distortion* tertukar dengan *Labeling* (205 sampel) dan *Should statement* (197 sampel). TF-IDF hanya melihat frekuensi kata tanpa konteks, sehingga kalimat netral dan distorsi ringan dengan kosakata mirip sulit dipisahkan.
- **Kelas minoritas**: *Fortune-telling* hanya benar 2 sampel dari seluruh fold.
- **Kelebihan**: model paling cepat dan sederhana, dengan recall macro tertinggi di antara ketiga model (sebagian karena memakai `class_weight='balanced'`).

### 2. BiLSTM (FastText 300d)

| Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Waktu (detik) |
|:--:|:--:|:--:|:--:|:--:|
| 55,43% | 45,99% | 37,70% | 39,36% | 29,17 |

- **Accuracy menyesatkan**: sedikit di atas SVM, tetapi F1 Macro jauh lebih rendah. Akurasinya ditopang kelas mayoritas, bukan kemampuan mengenali semua kelas.
- **Bias ke *No Distortion***: recall macro hanya 37,70%. Banyak kelas distorsi diprediksi sebagai *No Distortion*, terutama *Should statement* (232 sampel) dan *Labeling* (190 sampel).
- **Kelas minoritas**: *Fortune-telling* tidak pernah terprediksi benar (0 di semua fold). Pada fold pertama, *All-or-nothing* dan *Magnification or Minimization* juga 0.
- **Kurang stabil**: F1 Macro bergerak dari 32,3% (fold 1) sampai 43,4% (fold 5).
- **Dugaan penyebab**: embedding FastText statis (tidak kontekstual), data relatif kecil untuk model sekuensial, tidak ada penanganan *class imbalance*, serta prapemrosesan berat dan `MAX_LEN=35` yang mungkin membuang sebagian sinyal linguistik.

### 3. IndoBERT (`indobert-base-p2`)

| Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Waktu (detik) |
|:--:|:--:|:--:|:--:|:--:|
| 86,21% | 79,30% | 73,84% | 74,62% | 157,82 |

- **Terbaik dan konsisten**: Accuracy 85,2%–87,1% dan F1 Macro 72,6%–77,6% di seluruh fold.
- **Representasi kontekstual**: *self-attention* dua arah membuat makna kata menyesuaikan konteks kalimat. Teks juga dipakai apa adanya (tanpa stemming dan stopword removal), sehingga penanda seperti negasi dan penguat skala tetap terjaga.
- **Seimbang antar metrik**: precision 79,30% dan recall 73,84% tidak timpang, berbeda dengan SVM dan BiLSTM.
- **Kesalahan tersisa**: paling banyak pada *Personalization and Blame* yang diprediksi sebagai *No Distortion* (±70 sampel pada confusion matrix gabungan), kemungkinan karena tumpang tindih makna dengan kalimat netral.
- **Kelas minoritas**: *Fortune-telling* masih lemah (benar 1, 1, 1, 0, dan 4 sampel per fold), meski lebih baik dari BiLSTM.
- **Biaya**: ±18× lebih lama dari SVM dan ±5× lebih lama dari BiLSTM.

### Perbandingan Singkat

| Aspek | SVM | BiLSTM | IndoBERT |
|---|---|---|---|
| Pemahaman konteks | Tidak ada | Urutan kata, embedding statis | Kontekstual dua arah |
| Kebutuhan prapemrosesan | Tinggi | Tinggi | Tidak ada |
| Penanganan kelas minoritas | Cukup (berkat class weight) | Paling lemah | Terbaik, tapi masih lemah |
| Kecepatan training | Paling cepat | Menengah | Paling lambat |
| Cocok untuk | *Baseline* cepat | Eksperimen sekuensial | Performa maksimal |

## Keterbatasan

- SVM dan BiLSTM dijalankan dengan konfigurasi dasar **tanpa hyperparameter tuning**, sehingga performa optimalnya belum tergali.
- Perlakuan ketidakseimbangan kelas tidak seragam: SVM memakai `class_weight='balanced'`, sedangkan BiLSTM dan IndoBERT tidak.
- Satu dataset dan satu *random seed*, jadi hasil belum tentu berlaku umum.
- Dataset dan hasil bukan untuk diagnosis klinis. Model ini hanya studi perbandingan akademik.

## Pengembangan Selanjutnya

- Penyeimbangan data (augmentasi teks, oversampling, atau data sintetis dari model bahasa generatif)
- Hyperparameter tuning untuk SVM dan BiLSTM
- Eksplorasi transformer yang lebih ringan (DistilBERT / ALBERT Bahasa Indonesia)

## Cara Menjalankan

Notebook ditulis untuk **Google Colab** (GPU disarankan untuk IndoBERT).

1. Unduh dataset dari [Mendeley Data](https://data.mendeley.com/datasets/k84bkv8dkt/4), lalu unggah ke Google Drive.
2. Buka `cognitive_distortion_comparison.ipynb` di Colab.
3. Ubah path pembacaan CSV pada bagian *Load Dataset* sesuai lokasi file kamu.
4. Jalankan seluruh sel secara berurutan. FastText Indonesia (`cc.id.300.vec`) diunduh otomatis.

Dependensi utama: `pandas`, `numpy`, `scikit-learn`, `tensorflow`, `torch`, `transformers`, `Sastrawi`, `matplotlib`, `seaborn`.

## Struktur Repo

```
.
├── cognitive_distortion_comparison.ipynb   # Kode, hasil, dan analisis lengkap
└── README.md
```

## Penulis

**Davin Pratama**
Fakultas Teknologi Informasi, Universitas Tarumanagara
- Email: davin.535240027@stu.untar.ac.id

## Referensi

- Suputra dkk., *Cognitive Distortion Dataset for Text Classification in Bahasa Indonesia*, Mendeley Data, 2025.
- Saputra dkk., *Improved Cognitive Distortion Detection using IndoBERT and Important Words Approach for Bahasa Indonesia*, Int. J. Informatics Vis., 2025.
- Wilie dkk., *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*, 2020 (IndoBERT).
