<h1 align="center">Projek Rainfall</h1>

<p align="center">
  Repositori riset Python & Jupyter Notebook untuk analisis meteorologi, pengolahan curah hujan satelit (Google Earth Engine), pemodelan deep learning/machine learning (<b>LSTM</b>, <b>XGBoost</b>, <b>Bayesian LSTM</b>), serta framework imputasi celah panjang <b>Universal BiLSTM</b> di wilayah Kebumen dan ekosistem <b>Jerukagung Meteorologi • Meteo Sense</b>.
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3" /></a>
  <a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Jupyter-Notebook-f37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebook" /></a>
  <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-Keras-ff6f00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" /></a>
  <a href="https://earthengine.google.com/"><img src="https://img.shields.io/badge/Google-Earth_Engine-4285f4?style=for-the-badge&logo=googleearth&logoColor=white" alt="Google Earth Engine" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge" alt="License" /></a>
</p>

---

## Daftar Isi

1. [Arsitektur Pipeline Data & Model](#arsitektur-pipeline-data--model)
2. [Modul & Fitur Utama](#modul--fitur-utama)
3. [Sumber Dataset & Integrasi Ekosistem](#sumber-dataset--integrasi-ekosistem)
4. [Tech Stack](#tech-stack)
5. [Struktur Direktori](#struktur-direktori)
6. [Prasyarat & Cara Menjalankan](#prasyarat--cara-menjalankan)
7. [Catatan Keamanan & Lisensi](#catatan-keamanan--lisensi)

---

## Arsitektur Pipeline Data & Model

```mermaid
flowchart LR
  subgraph Input["Sumber Data Lokal & Cloud"]
    DL["Datalog Receiver (Main_Receiver / Riset_Receiver)"]
    GEE["Google Earth Engine (Script_GEE/)"]
    CSV_SAT["Google_Earth_Engine/Data_Satelit/*.csv"]
    CSV_AWS["Analisis_Meteorologi/cache_data/*.csv"]
  end

  subgraph Prep["Pra-Pemrosesan & Sync"]
    SYNC["sync_datalogs_to_firebase.py"]
    CLEAN["pembersihan_data_cuaca.py"]
  end

  subgraph Models["Eksperimen Model & Imputasi"]
    DL_MOD["DeepLearning_Satelit/ (LSTM & XGBoost)"]
    BAYES["LSTM_Bayesian/ (Bayesian Optimization)"]
    IMP["Model_Imputasi/framework/ (Universal BiLSTM)"]
  end

  subgraph Output["Artefak & Integrasi Ekosistem"]
    OUT["outputs/ (universal_bilstm.keras, metrik, plot)"]
    ADMIN["Meteo-Sense-Administrator (Sync & Inferensi)"]
    FB["Firebase RTDB"]
  end

  DL --> SYNC
  SYNC --> FB
  DL --> CSV_AWS
  GEE --> CSV_SAT
  CSV_SAT --> CLEAN
  CSV_AWS --> CLEAN
  CLEAN --> DL_MOD
  CLEAN --> BAYES
  CSV_AWS --> IMP
  DL_MOD --> OUT
  BAYES --> OUT
  IMP --> OUT
  CSV_SAT <--> ADMIN
  IMP --> ADMIN
```

---

## Modul & Fitur Utama

### 1. `Analisis_Meteorologi/` — Analisis AWS & Sinkronisasi Datalog
- Notebook eksplorasi dan audit data lapangan: `Analisis Bulanan.ipynb`, `cek_data.ipynb`, `cek_datalog.ipynb`, `delete_specific.ipynb`, `Firebase_Migration.ipynb`, `Open Meteo Analytic.ipynb`, `Open Meteo Climate.ipynb`.
- Utilitas sinkronisasi datalog receiver ke Firebase: `sync_datalogs_to_firebase.py`.
- Cache data observasi lokal (`cache_data/` untuk `id-01..id-05`, `id-11`, serta subfolder `clean/`) dan arsip datalog (`datalogs/Main_Receiver/`, `datalogs/Riset_Receiver/`).

### 2. `DeepLearning_Satelit/` — Pemodelan LSTM & XGBoost
- Pra-pemrosesan: `pembersihan_data_cuaca.py` / `.ipynb`.
- Pipeline pelatihan & evaluasi satelit maupun AWS: `model-ltsm-final.py` / `.ipynb`, `model-xgboost-final.py` / `.ipynb`, `model-unified-lstm-aws.ipynb`, `model-unified-xgboost-aws.ipynb`, `fine_tuning_pipeline.ipynb`, `inference_pipeline.ipynb`.
- Artefak evaluasi & visualisasi hasil inferensi di `outputs_inference/`, `results_lstm/`, dan `results_xgboost/`.

### 3. `Google_Earth_Engine/` — Dataset & Skrip Satelit
- `Script_GEE/` — Skrip pengambilan data satelit dan reanalisis.
- `Data_Satelit/` — Kumpulan CSV deret waktu titik referensi Kebumen yang juga disinkronkan oleh `Meteo-Sense-Administrator`:
  - `Data_Curah_Hujan_Kebumen.csv`
  - `ERA5_Hourly_All_Requested_Features.csv`
  - `ERA5_Land_Standard_Units_TimeSeries.csv`
  - `Rainfall_GSMaP_TimeSeries_UNIX.csv`
  - `Rainfall_IMERG_TimeSeries_UNIX.csv`
  - `Rainfall_Oya_TimeSeries_UNIX.csv`
  - `id-05_clear_data_hourly.csv`
- `Dokumen Analisis/` & `Hasil_Analisis/` — Dokumen dan keluaran analisis penelitian.

### 4. `LSTM_Bayesian/` — Optimasi Hyperparameter Bayesian
- Eksperimen Bayesian optimization untuk arsitektur LSTM (`model-lstm-bayesian-optimization.py` / `.ipynb`).
- Dokumentasi dan panduan pembacaan hasil (`PANDUAN_INTERPRETASI_PLOT_BAYESIAN.md`, `Interpretasi_Plot_Bayesian_LSTM.pdf` / `.tex`, `README.md`) serta output di `outputs_lstm_bayesian/`.

### 5. `Model_Imputasi/` — Framework Universal BiLSTM
- Paket modular di `framework/`: `network.py`, `preprocessor.py`, `physics_postprocess.py`, `spatial_transfer.py`, `boundary_bridge.py`, dan `evaluator.py`.
- Skrip pelatihan, benchmark, dan inferensi: `train_universal_bilstm.py`, `benchmark_evaluation.py`, `run_imputation_id05.py`.
- Notebook & dokumentasi kerja: `pipeline_imputasi_otomatis.ipynb`, `visualisasi_data_imputasi_id05.ipynb`, `FRAMEWORK_PLAN.md`, `LEARNED_RULES.md`, `WALKTHROUGH.md`, `laporan_audit_model_imputasi.md`.
- Output model & laporan di `outputs/` (`model/universal_bilstm.keras`, `scalers.joblib`, `node_map.joblib`, `imputed_data/`, `metrics/`, `plots/`, `reports/`).

---

## Sumber Dataset & Integrasi Ekosistem

| Komponen / Sumber | Path di Repositori | Peran dalam Ekosistem |
| :--- | :--- | :--- |
| **AWS & Datalog Receiver** | `Analisis_Meteorologi/cache_data/`, `datalogs/` | Data observasi lokal node `id-01..id-05` dan `id-11` |
| **GEE / Satelit CSV** | `Google_Earth_Engine/Data_Satelit/` | Target sinkronisasi bersama dengan `Meteo-Sense-Administrator` |
| **Universal BiLSTM & Bayesian LSTM** | `Model_Imputasi/framework/`, `LSTM_Bayesian/` | Sumber metodologi imputasi celah panjang & optimasi ML di `Meteo-Sense-Administrator` |

---

## Tech Stack

Repositori ini tidak memiliki `requirements.txt` atau `pyproject.toml` di root. Pustaka utama yang digunakan pada kode dan notebook:

| Kategori | Pustaka Utama |
| :--- | :--- |
| **Olah Data & Sains** | Python 3, `pandas`, `numpy`, `scipy`, `joblib` |
| **Machine Learning / DL** | `tensorflow` / Keras, `scikit-learn`, `xgboost` |
| **Cloud & Geospasial** | `earthengine-api` (GEE), Firebase, Open-Meteo |
| **Visualisasi & Notebook** | `matplotlib`, `seaborn`, Jupyter Notebook |

---

## Struktur Direktori

```text
Projek_Rainfall/
├── Analisis_Meteorologi/    # Notebook cuaca, sync Firebase, cache CSV & datalog receiver
├── DeepLearning_Satelit/    # Pipeline LSTM/XGBoost satelit & AWS + artefak evaluasi
├── Google_Earth_Engine/     # Script_GEE, Data_Satelit (CSV), Dokumen & Hasil Analisis
├── LSTM_Bayesian/           # Bayesian optimization LSTM & panduan interpretasi plot
├── Model_Imputasi/          # Framework Universal BiLSTM, benchmark & output model
├── ButterflyPlot.ipynb      # Notebook visualisasi pendukung
├── LICENSE                  # Lisensi repositori
└── README.MD
```

---

## Prasyarat & Cara Menjalankan

1. **Siapkan environment Python 3** (direkomendasikan Conda/venv terpisah untuk TensorFlow dan geospasial).
2. **Pasang pustaka yang diperlukan** sesuai modul yang dijalankan (`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `xgboost`, `tensorflow`, `earthengine-api`).
3. **Jalankan notebook** melalui VS Code / Jupyter, atau jalankan skrip utama langsung:
   ```bash
   python Model_Imputasi/train_universal_bilstm.py
   python Model_Imputasi/benchmark_evaluation.py
   python LSTM_Bayesian/model-lstm-bayesian-optimization.py
   ```

---

## Catatan Keamanan & Lisensi

- File kredensial service account Google/Firebase (`*.json`) disimpan lokal untuk autentikasi GEE/Firebase. **Jangan pernah** meng-commit file kredensial, token, atau private key ke Git; pastikan tetap berada di `.gitignore`.
- Repositori ini menggantikan struktur lama (`deep_learning/`, `deepnote/`, `Skripsi Rainfall Biner Prediction.ipynb`) yang sudah tidak ada di kode.
- Distribusi mengikuti file [LICENSE](LICENSE) di root repositori.
