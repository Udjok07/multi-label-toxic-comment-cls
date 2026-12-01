# Multi-Label Toxic Comment Classification

Project klasifikasi *toxic comments* menggunakan pendekatan **Multi-Label Text Classification** dengan arsitektur Transformer, yaitu **DistilRoBERTa-base**.

Project ini bertujuan untuk mengidentifikasi beberapa kategori toxic pada sebuah komentar secara bersamaan. Model memprediksi enam kategori toxic berdasarkan isi teks komentar.

## Project Overview

Klasifikasi dilakukan menggunakan enam label berikut:

| Label | Description |
|---|---|
| `toxic` | Komentar yang bersifat toxic |
| `severe_toxic` | Komentar dengan tingkat toxic yang parah |
| `obscene` | Komentar yang mengandung unsur tidak senonoh |
| `threat` | Komentar yang mengandung ancaman |
| `insult` | Komentar yang mengandung penghinaan |
| `identity_hate` | Komentar yang mengandung kebencian terhadap identitas tertentu |

Karena satu komentar dapat memiliki lebih dari satu kategori, project ini menggunakan pendekatan **Multi-Label Classification**, bukan Multi-Class Classification.

## Model Architecture

Model yang digunakan:

- **Pretrained Model:** DistilRoBERTa-base
- **Framework:** PyTorch
- **Transformer Library:** Hugging Face Transformers
- **Loss Function:** Binary Cross Entropy with Logits Loss (`BCEWithLogitsLoss`)
- **Optimizer:** AdamW
- **Activation Function:** Sigmoid untuk mengubah logits menjadi probabilitas prediksi.

Setiap output model menghasilkan enam logits yang merepresentasikan masing-masing kategori toxic.

## Dataset

Dataset yang digunakan berasal dari [Jigsaw Toxic Comment Classification Dataset](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge), menggunakan dataset mirror dari Hugging Face:

[Heliosoph/Jigsaw-Toxic-Comments](https://huggingface.co/datasets/Heliosoph/Jigsaw-Toxic-Comments)

Dataset terdiri dari komentar berbahasa Inggris dengan enam label klasifikasi toxic.

Tahapan persiapan dataset meliputi:

1. Dataset validation.
2. Exploratory Data Analysis (EDA).
3. Analisis distribusi label dan label co-occurrence.
4. Analisis panjang teks dan token.
5. Data preprocessing dan tokenization.
6. Pembagian data menjadi training set dan validation set menggunakan multilabel stratified splitting.

Test set disiapkan untuk evaluasi akhir model.

### Dataset Files

File dataset yang digunakan dalam project ini berada di dalam folder `data/`.

| File | Description |
|---|---|
| `toxic_data.csv` | Data komentar toxic |
| `non_toxic_data.csv` | Data komentar non-toxic |
| `toxic_test.csv` | Data toxic untuk kebutuhan test |
| `non_toxic_test.csv` | Data non-toxic untuk kebutuhan test |
| `train_toxic_split.csv` | Training set hasil pembagian dataset |
| `validation_toxic_split.csv` | Validation set hasil pembagian dataset |

Catatan: Nama file mengikuti struktur dataset lokal project. Gunakan file yang sesuai dengan tahapan eksperimen di notebook.

## Experimental Configuration

Konfigurasi dasar model:

| Parameter | Configuration |
|---|---|
| Model | `distilroberta-base` |
| Maximum Sequence Length | 257 |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epoch | 3 |
| Weight Decay | 0.01 |
| Random Seed | 42 |
| Number of Labels | 6 |
| Loss Function | BCEWithLogitsLoss |
| Optimizer | AdamW |

## Hyperparameter Experiments

Hyperparameter tuning dilakukan untuk menganalisis pengaruh learning rate, batch size, dan jumlah epoch terhadap performa model.

Kandidat hyperparameter yang diuji:

| Hyperparameter | Candidate Values |
|---|---|
| Learning Rate | 2e-5, 3e-5, 5e-5 |
| Batch Size | 16, 32 |
| Epoch | 3, 5 |

Eksperimen dilakukan secara bertahap dengan mempertahankan parameter lainnya agar pengaruh setiap hyperparameter dapat dianalisis.

### Experiment Stages

1. **Learning Rate Experiment**

   Menguji learning rate 2e-5, 3e-5, dan 5e-5 dengan konfigurasi batch size 16 dan 3 epoch.

2. **Batch Size Experiment**

   Menggunakan learning rate 2e-5 untuk membandingkan batch size 16 dan 32 dengan 3 epoch.

3. **Epoch Experiment**

   Menguji 3 dan 5 epoch menggunakan konfigurasi learning rate dan batch size terbaik dari eksperimen sebelumnya.

4. **Model Selection**

   Membandingkan hasil eksperimen untuk menentukan konfigurasi model terbaik berdasarkan performa validation set.

5. **Threshold Selection**

   Menguji beberapa nilai classification threshold menggunakan validation set setelah model terbaik ditentukan.

6. **Final Test Evaluation**

   Melakukan evaluasi akhir menggunakan test set dengan model dan threshold yang telah ditetapkan.

**Project Status:** Hyperparameter tuning masih berlangsung. Hasil akhir model dan threshold belum ditetapkan.

## Evaluation Metrics

Evaluasi model menggunakan beberapa metrik berikut:

- Micro Precision
- Micro Recall
- Micro F1-score
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-label Precision, Recall, dan F1-score
- Hamming Loss

Macro F1-score menjadi salah satu metrik utama dalam pemilihan model karena distribusi keenam label tidak seimbang.

## Project Structure

Struktur repository:

```text
Multi-Label-Toxic-Comment-Classification/
│
├── data/
│   ├── checkpoint_baseline/
│   │   └── baseline_evaluation.csv
│   │
│   ├── experiments/
│   │   ├── BatchSize_32/
│   │   ├── LR_3e-5/
│   │   ├── LR_5e-5/
│   │   └── learning_rate_evaluation.csv
│   │
│   ├── non_toxic_data.csv
│   ├── non_toxic_test.csv
│   ├── toxic_data.csv
│   ├── toxic_test.csv
│   ├── train_toxic_split.csv
│   └── validation_toxic_split.csv
│
├── gui/
│
├── notebooks/
│   ├── MultiLabelToxicCommentClassificationNotebook.ipynb
│   └── ProcessingDataTest.ipynb
│
├── src/
│
├── .gitignore
├── requirements.txt
└── README.md
```

Catatan:
- Checkpoint model (`.pt`, `.pth`) tidak disertakan dalam repository.
- Dataset CSV dan hasil evaluasi disertakan sesuai kebutuhan project.
- Folder `src` dan `gui` disiapkan untuk pengembangan tahap selanjutnya.

## Installation and Setup

Project ini dapat dijalankan menggunakan virtual environment Python.

Pengguna dapat menggunakan Miniconda, Anaconda, atau Python `venv`.

### 1. Clone Repository

```bash
git clone https://github.com/Udjok07/multi-label-toxic-comment-cls.git
```

Masuk ke direktori project:

```bash
cd Multi-Label-Toxic-Comment-Classification
```

### 2. Create Virtual Environment

**Option A — Miniconda**

```bash
conda create -n toxic-classification python=3.10
conda activate toxic-classification
```

**Option B — Python venv**

```bash
python -m venv .venv
```

Aktifkan environment pada Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Pastikan virtual environment sudah aktif.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install PyTorch

Instalasi PyTorch perlu disesuaikan dengan sistem operasi dan ketersediaan GPU masing-masing.

Untuk GPU NVIDIA, gunakan instruksi instalasi yang sesuai dari:

[PyTorch Official Installation Guide](https://pytorch.org/get-started/locally/)

### 5. Run Jupyter Notebook

Jalankan:

```bash
jupyter notebook
```

Kemudian buka notebook di dalam folder `notebooks/`.

## Hardware and Environment

Project dikembangkan menggunakan:

- Python
- PyTorch
- Hugging Face Transformers
- Jupyter Notebook
- Visual Studio Code
- NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)

Kebutuhan hardware dapat berbeda tergantung batch size, sequence length, dan konfigurasi eksperimen.

## Repository Notes

- Gunakan validation set untuk pemilihan model dan threshold.
- Test set hanya digunakan untuk evaluasi final.
- Jangan menggunakan test set untuk tuning hyperparameter atau threshold.
- Checkpoint model tidak disertakan dalam repository karena ukuran file yang besar.
- Pastikan dependency dan konfigurasi environment sesuai dengan perangkat yang digunakan.

## Author

Developed as a machine learning project focused on Multi-Label Toxic Comment Classification.

---

**Project Status:** In Development 🚧