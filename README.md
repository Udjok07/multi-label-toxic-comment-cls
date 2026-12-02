# Multi-Label Toxic Comment Classification

Project klasifikasi *toxic comments* menggunakan pendekatan **Multi-Label Text Classification** dengan arsitektur Transformer, yaitu **DistilRoBERTa-base**, lengkap dengan pipeline modular (`src/`) dan antarmuka web **ToxDet** berbasis Flask (`gui/`).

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

- **Pretrained Model:** `distilroberta-base`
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

## Experimental Configuration

Konfigurasi final model terbaik:

| Parameter | Configuration |
|---|---|
| Model | `distilroberta-base` |
| Maximum Sequence Length | 257 |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epoch | 3 |
| Weight Decay | 0.01 |
| Random Seed | 42 |
| Classification Threshold | 0.50 |
| Number of Labels | 6 |
| Loss Function | `BCEWithLogitsLoss` |
| Optimizer | `AdamW` |

## Hyperparameter Experiments & Threshold Selection

Hyperparameter tuning dilakukan secara bertahap untuk menganalisis pengaruh *learning rate*, *batch size*, dan jumlah *epoch* terhadap performa model pada validation set:

| Hyperparameter | Candidate Values | Selected |
|---|---|---|
| Learning Rate | `2e-5`, `3e-5`, `5e-5` | `2e-5` |
| Batch Size | `16`, `32` | `16` |
| Epoch | `3`, `5` | `3` |
| Threshold | `0.3`, `0.4`, `0.5`, `0.6`, `0.7` | `0.50` |

### Threshold Selection (Validation Set)

Pemilihan threshold dilakukan pada validation set dengan **Macro F1** sebagai metrik utama karena distribusi keenam label tidak seimbang (`data/experiments/threshold_selection_results.csv`):

| Threshold | Micro Precision | Micro Recall | Micro F1 | Macro Precision | Macro Recall | Macro F1 | Hamming Loss |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.7551 | 0.9499 | 0.8414 | 0.6048 | 0.8708 | 0.7029 | 0.1297 |
| 0.4 | 0.7853 | 0.9311 | 0.8520 | 0.6318 | 0.8294 | 0.7113 | 0.1171 |
| **0.5** | **0.8169** | **0.9095** | **0.8607** | **0.6673** | **0.7871** | **0.7198** | **0.1066** |
| 0.6 | 0.8435 | 0.8793 | 0.8610 | 0.6973 | 0.7292 | 0.7096 | 0.1028 |
| 0.7 | 0.8775 | 0.8323 | 0.8543 | 0.7459 | 0.6587 | 0.6838 | 0.1028 |

Threshold **0.50** dipilih karena menghasilkan **Macro F1** tertinggi (`0.7198`).

## Final Test Evaluation

Evaluasi akhir dilakukan pada test set menggunakan checkpoint terbaik (`checkpoint_epoch_3.pt`) dan threshold `0.50` (`data/final_evaluation/`):

### Overall Test Metrics

| Metric | Score |
|---|---|
| Micro Precision | 0.8233 |
| Micro Recall | 0.8920 |
| Micro F1 | 0.8563 |
| Macro Precision | 0.6649 |
| Macro Recall | 0.8125 |
| Macro F1 | 0.7229 |
| Hamming Loss | 0.1159 |

### Per-Label Classification Report (Test Set)

| Label | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `toxic` | 0.9763 | 0.9944 | 0.9853 | 6090 |
| `severe_toxic` | 0.3215 | 0.5913 | 0.4165 | 367 |
| `obscene` | 0.8236 | 0.8158 | 0.8197 | 3691 |
| `threat` | 0.5029 | 0.8341 | 0.6275 | 211 |
| `insult` | 0.7423 | 0.8488 | 0.7920 | 3427 |
| `identity_hate` | 0.6228 | 0.7907 | 0.6968 | 712 |

## Web GUI (ToxDet)

Project ini dilengkapi antarmuka web **ToxDet** yang dibangun dengan **Flask + HTML/CSS/JavaScript** di folder `gui/` dan terintegrasi langsung dengan `src/inference.py`.

Fitur utama UI:
- Input komentar teks dengan *live character counter* dan tombol *Hapus teks*.
- Analisis multi-label secara langsung melalui endpoint `POST /predict`.
- Ringkasan label yang diprediksi (`X / 6`) beserta badge label aktif.
- Pengaturan **Threshold** dinamis dengan garis penanda pada *progress bar* probabilitas setiap label.

## Project Structure

Struktur repository:

```text
Multi-Label-Toxic-Comment-Classification/
│
├── data/
│   ├── checkpoint_baseline/
│   │   └── baseline_evaluation.csv
│   ├── experiments/
│   │   ├── BatchSize_32/
│   │   ├── Epoch_5_BS_16/
│   │   ├── LR_3e-5/
│   │   ├── LR_5e-5/
│   │   ├── batch_size_32_evaluation.csv
│   │   ├── epoch_5_evaluation.csv
│   │   ├── learning_rate_evaluation.csv
│   │   └── threshold_selection_results.csv
│   ├── final_evaluation/
│   │   ├── final_test_classification_report.csv
│   │   ├── final_test_metrics.csv
│   │   └── final_test_predictions.csv
│   ├── non_toxic_data.csv
│   ├── non_toxic_test.csv
│   ├── toxic_data.csv
│   ├── toxic_test.csv
│   ├── train_toxic_split.csv
│   └── validation_toxic_split.csv
│
├── gui/
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css
│   │   └── js/
│   │       └── app.js
│   ├── templates/
│   │   └── index.html
│   └── app.py
│
├── notebooks/
│   ├── MultiLabelToxicCommentClassificationNotebook_Temp2.ipynb
│   └── ProcessingDataTest.ipynb
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── inference.py
│   ├── model.py
│   ├── preprocessing.py
│   └── train.py
│
├── check_checkpoint.py
├── test_evaluation.py
├── test_inference.py
├── test_model.py
├── test_preprocessing.py
├── test_train.py
├── .gitignore
├── requirements.txt
└── README.md
```

Catatan:
- Checkpoint model (`.pt`, `.pth`) tidak disertakan dalam repository karena ukuran file yang besar.
- Dataset CSV dan hasil evaluasi disertakan sesuai kebutuhan project.

## Installation and Setup

Project ini dapat dijalankan menggunakan virtual environment Python (Miniconda, Anaconda, atau Python `venv`).

### 1. Clone Repository

```bash
git clone https://github.com/Udjok07/multi-label-toxic-comment-cls.git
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

Instalasi PyTorch perlu disesuaikan dengan sistem operasi dan ketersediaan GPU masing-masing. Untuk GPU NVIDIA, gunakan instruksi instalasi dari [PyTorch Official Installation Guide](https://pytorch.org/get-started/locally/).

## How to Run

### 1. Menjalankan Web GUI (ToxDet)

Pastikan model checkpoint (`data/checkpoint_baseline/checkpoint_epoch_3.pt`) tersedia, lalu jalankan dari root folder project:

```bash
python gui/app.py
```

Buka browser dan akses `http://127.0.0.1:5000`.

### 2. Menjalankan Pengujian Inference (CLI)

```bash
python test_inference.py
```

### 3. Menjalankan Jupyter Notebook

```bash
jupyter notebook
```

Kemudian buka notebook di dalam folder `notebooks/`.

## Hardware and Environment

Project dikembangkan menggunakan:

- Python
- PyTorch
- Hugging Face Transformers
- Flask
- Jupyter Notebook
- Visual Studio Code
- NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)

Kebutuhan hardware dapat berbeda tergantung batch size, sequence length, dan konfigurasi eksperimen.

## Repository Notes

- Validation set digunakan untuk pemilihan model dan threshold.
- Test set hanya digunakan untuk evaluasi final.
- Checkpoint model tidak disertakan dalam repository karena ukuran file yang besar.
- Pastikan dependency dan konfigurasi environment sesuai dengan perangkat yang digunakan.

## Author

Developed by **Udjok** (2026) as a machine learning project focused on Multi-Label Toxic Comment Classification.

---

**Project Status:** Completed ✅