# Projek Rainfall

Repositori riset Python dan Jupyter Notebook untuk analisis meteorologi, pengolahan deret waktu curah hujan satelit (Google Earth Engine), pemodelan deep learning/machine learning (LSTM, XGBoost, Bayesian-optimized LSTM), dan framework imputasi celah panjang berbasis **Universal BiLSTM**. Dataset hasil ekstraksi di `Google_Earth_Engine/Data_Satelit/` dan modul model terpilih juga digunakan/diintegrasikan oleh `Meteo-Sense-Administrator`.

## Stack & Dependensi Utama

Repositori ini tidak memiliki `requirements.txt` atau `pyproject.toml`. Berdasarkan skrip Python dan notebook yang ada, pustaka utama yang digunakan meliputi:

- **Olah Data & Sains:** Python 3, `pandas`, `numpy`, `scipy`, `joblib`
- **Machine Learning & Deep Learning:** `tensorflow` / Keras, `scikit-learn`, `xgboost` (plus optimasi Bayesian di `LSTM_Bayesian/`)
- **Geospasial & Cloud Data:** Google Earth Engine (`earthengine-api`), Open-Meteo, Firebase (untuk sinkronisasi datalog)
- **Visualisasi & Notebook:** `matplotlib`, `seaborn`, Jupyter Notebook

## Modul & Fitur Aktif

1. **`Analisis_Meteorologi/`**
   - Notebook analisis dan utilitas data AWS (`Analisis Bulanan.ipynb`, `cek_data.ipynb`, `cek_datalog.ipynb`, `delete_specific.ipynb`, `Firebase_Migration.ipynb`, `Open Meteo Analytic.ipynb`, `Open Meteo Climate.ipynb`).
   - Skrip sinkronisasi datalog receiver ke Firebase: `sync_datalogs_to_firebase.py`.
   - Penyimpanan cache CSV lokal (`cache_data/` untuk `id-01..id-05`, `id-11`, serta subfolder `clean/`) dan datalog mentah (`datalogs/Main_Receiver/`, `datalogs/Riset_Receiver/`).

2. **`DeepLearning_Satelit/`**
   - Pembersihan data cuaca (`pembersihan_data_cuaca.py` / `.ipynb`).
   - Pelatihan & inferensi model satelit dan AWS: `model-ltsm-final.py` / `.ipynb`, `model-xgboost-final.py` / `.ipynb`, `model-unified-lstm-aws.ipynb`, `model-unified-xgboost-aws.ipynb`, `fine_tuning_pipeline.ipynb`, dan `inference_pipeline.ipynb`.
   - Output metrik, perbandingan aktual vs prediksi, dan artefak hasil (`outputs_inference/`, `results_lstm/`, `results_xgboost/`).

3. **`Google_Earth_Engine/`**
   - `Script_GEE/` — Skrip pengambilan data satelit & reanalisis.
   - `Data_Satelit/` — Dataset deret waktu CSV titik referensi Kebumen yang ikut disinkronkan oleh `Meteo-Sense-Administrator`:
     - `Data_Curah_Hujan_Kebumen.csv`
     - `ERA5_Hourly_All_Requested_Features.csv`
     - `ERA5_Land_Standard_Units_TimeSeries.csv`
     - `Rainfall_GSMaP_TimeSeries_UNIX.csv`
     - `Rainfall_IMERG_TimeSeries_UNIX.csv`
     - `Rainfall_Oya_TimeSeries_UNIX.csv`
     - `id-05_clear_data_hourly.csv`
   - `Dokumen Analisis/` & `Hasil_Analisis/` — Dokumen dan keluaran analisis penelitian.

4. **`LSTM_Bayesian/`**
   - Eksperimen optimasi hyperparameter Bayesian untuk LSTM: `model-lstm-bayesian-optimization.py` / `.ipynb`.
   - Panduan dan dokumentasi interpretasi plot (`PANDUAN_INTERPRETASI_PLOT_BAYESIAN.md`, `Interpretasi_Plot_Bayesian_LSTM.pdf`/`.tex`, `README.md`) serta output di `outputs_lstm_bayesian/`.

5. **`Model_Imputasi/`**
   - Framework imputasi modular di `framework/`: `network.py`, `preprocessor.py`, `physics_postprocess.py`, `spatial_transfer.py`, `boundary_bridge.py`, `evaluator.py`.
   - Skrip pelatihan, evaluasi & eksekusi: `train_universal_bilstm.py`, `benchmark_evaluation.py`, `run_imputation_id05.py`.
   - Notebook & dokumentasi: `pipeline_imputasi_otomatis.ipynb`, `visualisasi_data_imputasi_id05.ipynb`, `FRAMEWORK_PLAN.md`, `LEARNED_RULES.md`, `WALKTHROUGH.md`, `laporan_audit_model_imputasi.md`.
   - Artefak terlatih & laporan di `outputs/` (`model/universal_bilstm.keras`, `scalers.joblib`, `node_map.joblib`, `imputed_data/`, `metrics/`, `plots/`, `reports/`).

6. **Root:** `ButterflyPlot.ipynb`, `LICENSE`, dan file visualisasi pendukung.

## Struktur Direktori Inti

```text
Projek_Rainfall/
├── Analisis_Meteorologi/    # Notebook cuaca, sync Firebase, cache CSV & datalog receiver
├── DeepLearning_Satelit/    # Pipeline LSTM/XGBoost satelit & AWS + artefak evaluasi
├── Google_Earth_Engine/     # Script_GEE, Data_Satelit (CSV), Dokumen & Hasil Analisis
├── LSTM_Bayesian/           # Bayesian optimization LSTM & panduan interpretasi plot
├── Model_Imputasi/          # Framework Universal BiLSTM, benchmark & output model
├── ButterflyPlot.ipynb
└── README.MD
```

## Prasyarat & Cara Menjalankan

1. Siapkan environment Python 3 (direkomendasikan Conda/venv terpisah untuk dependensi TensorFlow dan geospatial).
2. Pasang paket yang dibutuhkan modul yang akan dijalankan (contoh umum): `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `xgboost`, `tensorflow`, `earthengine-api`.
3. Jalankan notebook di VS Code / Jupyter atau eksekusi skrip Python langsung dari direktori modul masing-masing, contoh:
   ```bash
   python Model_Imputasi/train_universal_bilstm.py
   python Model_Imputasi/benchmark_evaluation.py
   python LSTM_Bayesian/model-lstm-bayesian-optimization.py
   ```

## Catatan Keamanan & Operasional

- File kredensial service account Google/Firebase (`*.json`) berada di lokal untuk autentikasi GEE/Firebase. **Jangan pernah** meng-commit file kredensial, token, atau private key ke Git; pastikan tetap tercantum di `.gitignore`.
- Folder `Google_Earth_Engine/Data_Satelit/` menjadi target pembaruan bersama oleh pipeline `Meteo-Sense-Administrator`.
- Repositori ini tidak lagi memuat struktur lama `deep_learning/`, `deepnote/`, ataupun `requirements.txt` yang sebelumnya dirujuk pada versi README lama.
