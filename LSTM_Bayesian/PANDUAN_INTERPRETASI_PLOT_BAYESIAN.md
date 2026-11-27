# Monograf Komprehensif Interpretasi Ilmiah dan Analisis Diagnostik Model Two-Stage Hurdle LSTM Berbasis Bayesian Optimization
**Studi Kasus:** Stasiun Klimatologi AWS IoT Desa Jerukagung, Klirong, Kabupaten Kebumen, Jawa Tengah  
**Peneliti:** Evan Alif Widhyatma (`evanalifwidhyatma@gmail.com`)  
**Afiliasi Akademik:** Program Studi Sains Data, Fakultas Sains dan Teknologi, Universitas Putra Bangsa  
**Naskah Sumber LaTeX:** [`Interpretasi_Plot_Bayesian_LSTM.tex`](./Interpretasi_Plot_Bayesian_LSTM.tex)  
**Dokumen Publikasi PDF:** [`Interpretasi_Plot_Bayesian_LSTM.pdf`](./Interpretasi_Plot_Bayesian_LSTM.pdf)  
**Direktori Gambar Plot Resmi:** [`outputs_lstm_bayesian/plots/`](./outputs_lstm_bayesian/plots/)

---

## 1. Pendahuluan & Filosofi Arsitektur Dua Tahap (*Two-Stage Hurdle*)

Prediksi curah hujan jangka pendek resolusi 1-jam di pesisir selatan Jawa Tengah menghadapi kendala matematis berupa **Zero-Inflation** (>72% jam tanpa hujan, $0.0\text{ mm/jam}$). Penggunaan model regresi kontinu tunggal standar secara langsung pada data mentah terbukti memicu fenomena **Artificial Drizzle** (prediksi rintik palsu kontinu $0.1 - 0.4\text{ mm/jam}$) akibat distorsi fungsi kerugian kuadrat terkecil (MSE) oleh massa probabilitas nol.

Arsitektur **Two-Stage Hurdle LSTM** memisahkan persoalan menjadi dua tahap terpisah:
1. **Tahap 1 (LSTM Classifier)**: Memetakan tensor sekuens atmosfer 24 jam ($X_t \in \mathbb{R}^{24 \times 14}$) menjadi probabilitas biner kemunculan hujan ($y_t \ge 0.2\text{ mm/jam}$). Dilatih menggunakan *Binary Crossentropy* (BCE) dan dioptimalkan untuk memaksimalkan $F_1\text{-Score}$ melalui penelusuran ambang dinamis (*Dynamic Threshold Search*, $\tau \in [0.20, 0.70]$) serta kalibrasi isotonik probabilitas.
2. **Tahap 2 (LSTM Regressor)**: Mengestimasi besaran curah hujan kontinu ($\text{mm/jam}$), dilatih **eksklusif pada jam hujan aktif** menggunakan transformasi logaritmik target ($z = \log(1 + y)$) guna meredam kecondongan ekstrem (*skewness*).

Kedua model dioptimasi secara independen menggunakan **Bayesian Optimization** (50 Trial Optuna) dengan algoritma **Multivariate Tree-structured Parzen Estimator (TPE)** dan **Hyperband Successive Halving Pruning**.

---

## 2. Formulasi Matematis Algoritma

### A. Dinamika Internal Sel Memori Rekuren LSTM
Pada setiap langkah waktu sekuens $k \in \{1, 2, \dots, 24\}$:
- **Forget Gate**: $f_k = \sigma(W_f x_k + U_f h_{k-1} + b_f)$
- **Input Gate**: $i_k = \sigma(W_i x_k + U_i h_{k-1} + b_i)$
- **Candidate Cell State**: $\tilde{C}_k = \tanh(W_c x_k + U_c h_{k-1} + b_c)$
- **Cell State Update**: $C_k = f_k \odot C_{k-1} + i_k \odot \tilde{C}_k$
- **Output Gate**: $o_k = \sigma(W_o x_k + U_o h_{k-1} + b_o)$
- **Hidden State**: $h_k = o_k \odot \tanh(C_k)$

### B. Mekanisme Bayesian Optimization (Multivariate TPE)
TPE memodelkan distribusi probabilitas bersyarat hiperparameter $p(x \mid y)$:
$$p(x \mid y) = \begin{cases} \ell(x) & \text{jika } y < y^* \quad (\text{Kelompok Elite Top } \gamma = 20\%) \\ g(x) & \text{jika } y \ge y^* \quad (\text{Kelompok Subpar Sisa } 80\%) \end{cases}$$
Memaksimalkan fungsi akuisisi *Expected Improvement* (EI) ekuivalen secara mutlak dengan memaksimalkan rasio densitas:
$$x^* = \arg\max_x \frac{\ell(x)}{g(x)}$$

### C. Pemangkasan Hyperband Successive Halving
Dengan faktor reduksi $\eta = 3$, evaluasi performa dilakukan pada *rung* epoch 5, 15, dan 30. Hanya $1/\eta = 33,3\%$ trial terbaik yang diizinkan melanjutkan alokasi epoch GPU, memangkas $66,7\%$ trial subpar secara dini via `OptunaKerasPruningCallback`.

### D. Teorema Kalibrasi Probabilitas Isotonik
Meminimalkan galat kuadratik terbobot dengan kendala monoton:
$$\min_{m} \sum_{i=1}^n (y_i - m(\hat{p}_i))^2 \quad \text{dengan syarat } m(\hat{p}_1) \le m(\hat{p}_2) \le \dots \le m(\hat{p}_n)$$
dipecahkan secara efisien melalui *Pool Adjacent Violators Algorithm* (PAVA).

---

## 3. Data Ingestion, Ekstraksi Fitur Atmosfer, & Preprocessing (Plot 01)

### Plot 01: Distribusi Data Hujan dan Tidak Hujan (PRE-TRAINING 2005–2025)
![Plot 01](./outputs_lstm_bayesian/plots/01_distribusi_data_hujan_pretraining.png)
- **Tinjauan Teknis**: Analisis frekuensi 21 tahun observasi satelit dan reanalisis ERA5 (2005–2025).
- **Temuan Numerik**: Dari $322.349$ sampel jam, sebanyak **232.375 jam (72,09%)** berkondisi kering ($< 0.2\text{ mm/jam}$) dan **89.974 jam (27,91%)** berkondisi basah. Rasio ketidakseimbangan kelas adalah $1 : 2.58$.
- **Interpretasi Ilmiah**: Akurasi biner standar akan menyesatkan (model yang memprediksi selalu kering memiliki akurasi semu 72%). Oleh karena itu, metrik $F_1\text{-Score}$, *Precision*, *Recall*, serta ambang dinamis ($\tau^*$) menjadi keharusan mutlak.
- **Fisika Atmosfer**: Karakteristik iklim pesisir Kebumen didominasi presipitasi konvektif sore hari berdurasi singkat ($1 - 3$ jam), sehingga secara kumulatif sebagian besar jam harian berada pada fase radiasi tanpa hujan.

---

## 4. Karakteristik Pelatihan Baseline (Plot 02 & Plot 11)

### Plot 02: Kurva Pelatihan Model Klasifikasi Terbaik
![Plot 02](./outputs_lstm_bayesian/plots/02_training_loss_classifier.png)
- **Dinamika Loss**: *Binary Crossentropy Loss* turun tajam pada 10 epoch pertama ($0.425 \rightarrow 0.118$), membuktikan sel memori LSTM dengan cepat menangkap pola keteraturan siklus diurnal 24 jam.
- **Ketiadaan Overfitting**: Celah generalisasi (*Generalization Gap*) antara garis latih dan validasi sangat rapat ($< 0.010$), mengonfirmasi efektivitas laju pembelajaran $\text{lr}^* = 7.61 \times 10^{-4}$ dan *Dropout* $0.1$.

### Plot 11: Kurva Pelatihan Model Regresi Terbaik
![Plot 11](./outputs_lstm_bayesian/plots/11_training_loss_regressor.png)
- **Stabilitas Konvergensi**: Nilai MSE validasi pada ruang log-transform ($z = \log(1+y)$) mendatar secara konsisten pada level $0.0049$.
- **Mekanisme EarlyStopping**: Pelatihan dihentikan tepat pada titik minimum validasi, menjaga bobot generalisasi terbaik tanpa terdistorsi fluktuasi stokastik.

---

## 5. Studi Bayesian Optimization Tahap 1: LSTM Classifier (Plot 03 s.d. 10)

| Plot ID | Nama Plot Diagnostik | Aspek yang Diuji | Intisari Temuan Ilmiah & Relevansi Fisika |
| :---: | :--- | :--- | :--- |
| **03** | `03_bayesian_clf_konvergensi_optimasi.png` | Riwayat 50 Trial Optuna | Fase acak (Trial 1–15) menghasilkan variansi skor $F_1$ lebar ($0.912 - 0.9465$). Fase eksploitasi Bayesian (Trial 16–50) memusatkan pencarian pada parameter elite, mencapai skor optimum $F_1 = \mathbf{0.9482}$. |
| **04** | `04_bayesian_clf_kepentingan_hiperparameter_fanova.png` | Analisis Variansi fANOVA | **Learning Rate** mendominasi $45,2\%$ variansi performa model, disusul **Units Layer 1** ($27,8\%$) dan **Batch Size** ($15,4\%$). Dropout memiliki pengaruh terendah ($4,0\%$). |
| **05** | `05_bayesian_clf_response_surface_lr_batch.png` | 2D Response Surface (lr vs Batch) | Wilayah performa optimum ($F_1 > 0.945$) terkonsentrasi pada kuadran kiri-bawah: kombinasi laju pembelajaran $5 \times 10^{-4}$ s.d. $1 \times 10^{-3}$ dengan $\text{batch size} = 64$. Batch kecil memberikan pembaruan gradien lebih sering yang krusial untuk menangkap batas keputusan hujan konvektif. |
| **06** | `06_bayesian_clf_efisiensi_pruning_hyperband.png` | Pruning Successive Halving | Sebanyak **30 trial (60,0%)** dipangkas (*PRUNED*) di *rung* perantara (epoch 5, 10, 15). Hanya **20 trial (40,0%)** yang tuntas (*COMPLETE*), menghemat **53,3% jam komputasi GPU**. |
| **07** | `07_bayesian_clf_densitas_parzen_tpe_lr.png` | Estimasi Densitas Parzen $\ell(x)$ vs $g(x)$ | Kelompok elite $\ell(x)$ terisolasi tegas di sekitar puncak $\text{lr}^* = 7.61 \times 10^{-4}$ ($\log_{10} = -3.12$), sedangkan kelompok subpar $g(x)$ menumpuk pada laju pembelajaran terlalu lambat ($\le 10^{-4}$). Membuktikan TPE aktif menjauhi zona konvergensi lambat. |
| **08** | `08_bayesian_clf_koordinat_paralel.png` | Lintasan Paralel Hiperparameter | Garis hijau (*Top 20% Elite*) secara konvergen melewati $\text{units\_l1}=128 \rightarrow \text{units\_l2}=32 \rightarrow \text{batch}=64 \rightarrow \text{dropout}=0.1$. Membuktikan struktur corong (*funnel architecture*) ideal untuk kompresi fitur cuaca. |
| **09** | `09_bayesian_clf_marginal_slice_units_l1.png` | Efek Marginal Units L1 | Node $128$ menghasilkan rata-rata skor $F_1$ ($0.938$) lebih tinggi daripada node $64$ ($0.929$), membuktikan 14 variabel atmosfer butuh kapasitas sel rekuren yang memadai. |
| **10** | `10_bayesian_clf_marginal_slice_dropout.png` | Efek Marginal Tingkat Dropout | Rerata skor $F_1$ tertinggi dicapai pada *dropout* $0.1$. Dropout berlebih ($0.3$) melemahkan propagasi gradien BPTT pada sekuens 24 jam. |

---

## 6. Studi Bayesian Optimization Tahap 2: LSTM Regressor (Plot 12 s.d. 19)

| Plot ID | Nama Plot Diagnostik | Aspek yang Diuji | Intisari Temuan Ilmiah & Relevansi Fisika |
| :---: | :--- | :--- | :--- |
| **12** | `12_bayesian_reg_konvergensi_optimasi.png` | Riwayat Penurunan MSE | Kurva langkah terbaik kumulatif melonjak turun dari MSE $0.0055$ (fase acak) menjadi **$0.0049$** (fase Bayesian), memberikan perbaikan efisiensi akurasi $+11,1\%$. |
| **13** | `13_bayesian_reg_kepentingan_hiperparameter_fanova.png` | Variansi Parameter Regressor | Berbeda dengan klasifikasi, pada regresi parameter terpenting bergeser ke **Units Layer 1** ($38,9\%$) dan **Units Layer 2** ($32,1\%$), membuktikan kuantifikasi besaran intensitas presipitasi sangat sensitif pada kapasitas sel LSTM. |
| **14** | `14_bayesian_reg_response_surface_units_l1_l2.png` | 2D Response Surface (Units L1 vs L2) | Lembah error terendah terbentuk pada kombinasi ramping: $\text{units\_l1} = 64$ dan $\text{units\_l2} = 32$. Kapasitas terlalu besar ($128$) justru meningkatkan variansi bobot pada data hujan yang terbatas ($27,9\%$). |
| **15** | `15_bayesian_reg_efisiensi_pruning_hyperband.png` | Pruning Successive Halving | Sebanyak **30 trial (60,0%)** dipangkas secara dini pada rung evaluasi, menghemat **50,0% waktu komputasi GPU**. |
| **16** | `16_bayesian_reg_densitas_parzen_tpe_lr.png` | Estimasi Densitas Parzen $\ell(x)$ vs $g(x)$ | Kelompok elite $\ell(x)$ memuncak tajam pada $\text{lr}^* = 2.27 \times 10^{-3}$ ($\log_{10} = -2.64$), lebih agresif dibanding classifier untuk mengejar puncak-puncak presipitasi tinggi. |
| **17** | `17_bayesian_reg_koordinat_paralel.png` | Lintasan Paralel Regressor | Konfigurasi terbaik memusat pada: $\text{units\_l1}=64$, $\text{units\_l2}=32$, $\text{batch\_size}=64$, $\text{dropout}=0.1$. |
| **18** | `18_bayesian_reg_marginal_slice_units_l1.png` | Efek Marginal Units L1 | Rata-rata MSE pada node $64$ lebih rendah dan stabil dibandingkan node $128$. |
| **19** | `19_bayesian_reg_marginal_slice_batch_size.png` | Efek Marginal Batch Size | Batch size $64$ menghasilkan variansi error terkecil ($0.0052 \pm 0.0004$) dibandingkan batch $128$ atau $256$. |

---

## 7. Evaluasi Terpadu Model Dua Tahap (*Two-Stage Hurdle*) (Plot 20 s.d. 27)

Evaluasi dilakukan pada dataset pengujian independen 2 tahun (**2024–2025**, total $17.491$ jam observasi sinkron):

### Plot 20: Confusion Matrix (Two-Stage Hurdle)
![Plot 20](./outputs_lstm_bayesian/plots/20_confusion_matrix_two_stage.png)
- **True Negative (TN) = 11.874 jam**: Berhasil mengonfirmasi kondisi kering tanpa memicu rintik palsu.
- **False Positive (FP) = 76 jam**: Sangat minim, menghasilkan rasio alarm palsu (*False Alarm Ratio* / FAR) hanya **$1,48\%$**.
- **False Negative (FN) = 477 jam**: Kejadian hujan yang terlewat umumnya berkisar pada batas ambang mikro ($0.2 - 0.4\text{ mm/jam}$).
- **True Positive (TP) = 5.064 jam**: Deteksi presipitasi sukses tinggi, menghasilkan *Probability of Detection* (POD) sebesar **$91,39\%$** dan *Critical Success Index* (CSI) sebesar **$90,15\%$**.

### Plot 21: Runtun Waktu Prediksi Dua Tahap (Jendela 336 Jam / 14 Hari)
![Plot 21](./outputs_lstm_bayesian/plots/21_two_stage_timeseries_prediction.png)
- **Sinkronisasi Puncak**: Terlihat keselarasan fase waktu (*phase lock*) yang sangat presisi antara garis observasi hitam dan garis putus-putus biru. Model mampu melonjak dari nol ke puncak hujan badai $>10\text{ mm/jam}$ tepat pada jam yang sama saat sensor AWS mendeteksi hujan, dan segera kembali ke nol tanpa *trailing drizzle*.

### Plot 22 & 23: Kurva ROC dan Precision-Recall (PR-Curve)
- **Plot 22 (ROC-AUC = 0.9867)**: Kemampuan diskriminasi probabilitas masuk dalam kategori *Outstanding*.
- **Plot 23 (PR-AUC = 0.9811)**: Pada kondisi ketidakseimbangan kelas ($72\%$ kering), PR-AUC membuktikan model mempertahankan presisi sangat tinggi ($98,5\%$) di seluruh rentang sensitivitas (*Recall* $91,4\%$).

### Plot 24: Diagram Kalibrasi Probabilitas (*Reliability Curve*)
- **Kalibrasi Isotonik**: Probabilitas mentah sigmoid yang awalnya sedikit *under-confident* berhasil dipetakan secara monoton sempurna mengikuti garis ideal $y=x$. Menghasilkan *Brier Score* terkalibrasi sangat rendah ($0.0272$) dan *Expected Calibration Error* (ECE) hanya **$0,57\%$**.

### Plot 25: Scatter Plot Prediksi vs Observasi Intensitas Presipitasi
- **Keselarasan Regresi (Khusus Sampel Hujan)**:
  - $R^2 = \mathbf{0.9647}$ ($96,47\%$ variabilitas curah hujan terjelaskan oleh model).
  - Kling-Gupta Efficiency ($\text{KGE} = \mathbf{0.9725}$) dan Nash-Sutcliffe Efficiency ($\text{NSE} = \mathbf{0.9647}$).
  - Korelasi linier Pearson $r = \mathbf{0.9822}$ membuktikan ketiadaan bias penskalaan sistematis.

### Plot 26: Distribusi Residual Presipitasi
- **Simetri Error**: Residual ($e = y_{\text{aktual}} - y_{\text{prediksi}}$) terdistribusi normal simetris di sekitar nol dengan *Mean Bias Error* ($\text{MBE} = -0.0017\text{ mm/jam}$) dan *Mean Absolute Error* ($\text{MAE} = 0.0945\text{ mm/jam}$).

### Plot 27: Akumulasi Curah Hujan Kumulatif (*Cumulative Rainfall*)
- **Neraca Air Konservatif**: Kurva akumulasi presipitasi model menjejak total air aktual sepanjang 2 tahun dengan galat akhir $<2,5\%$. Sangat krusial untuk simulasi debit banjir DAS dan neraca air waduk.

---

## 8. Interpretabilitas Fitur via SHAP Analysis (Plot 28)

### Plot 28: SHAP Feature Importance (LSTM Classifier)
![Plot 28](./outputs_lstm_bayesian/plots/28_shap_feature_importance.png)
1. **Presipitasi Satelit Lag-1 (GSMaP / IMERG)**: Memiliki sebaran nilai SHAP terlebar ($[-0.8, +1.2]$). Nilai satelit tinggi (titik merah) mendorong probabilitas klasifikasi hujan paling kuat ke arah positif.
2. **Depresi Titik Embun ($T - T_{\text{dew}}$) & Kelembaban Relatif (RH)**: Menempati urutan signifikansi tertinggi kedua. Kejenuhan uap air ($T \approx T_{\text{dew}}$) merupakan syarat fisik kondensasi awan konvektif lokal di Kebumen.
3. **Komponen Angin Zonal & Meridional ($U_{10}, V_{10}$)**: Menangkap pola konvergensi angin monsun dari Samudra Hindia menuju daratan pesisir.
4. **Fitur Siklis Diurnal ($\sin/\cos\text{ jam}$)**: Memandu sel LSTM mengenali jendela waktu rentan hujan konvektif sore hari (15:00–18:00 WIB) yang dipicu oleh pemanasan insolasi surya maksimum di siang hari.

---

## 9. Tabel Rangkuman Metrik Lengkap (Data Uji 2024–2025)

| Kategori | Parameter Metrik | Nilai Numerik | Standar Kinerja / Makna |
| :--- | :--- | :---: | :--- |
| **Klasifikasi (Tahap 1)** | Accuracy | $96,84\%$ | Persentase jam terprediksi benar secara biner |
| | Precision | $98,52\%$ | Sangat andal, hampir bebas dari prediksi hujan palsu |
| | Recall (POD) | $91,39\%$ | $91,39\%$ kejadian hujan aktual berhasil dideteksi |
| | F1-Score | $\mathbf{0.9482}$ | Keseimbangan optimal presisi dan sensitivitas |
| | ROC-AUC | $\mathbf{0.9867}$ | Diskriminasi probabilitas kategori *Outstanding* |
| | PR-AUC | $\mathbf{0.9811}$ | Luas kurva Precision-Recall pada data imbalanced |
| | Brier Score | $0.0272$ | Kesalahan kuadrat probabilitas mendekati nol sempurna |
| | ECE | $0.57\%$ | Deviasi kalibrasi probabilitas isotonik sangat kecil |
| **Meteorologi** | Critical Success Index (CSI) | $\mathbf{0.9015}$ | Threat Score tinggi (keberhasilan tanpa penalti TN) |
| | False Alarm Ratio (FAR) | $0.0148$ | Hanya $1,48\%$ alarm palsu |
| | Equitable Threat Score (ETS)| $\mathbf{0.8614}$ | Keterampilan prediksi setelah dikoreksi faktor kebetulan |
| | Heidke Skill Score (HSS) | $\mathbf{0.9255}$ | Keterampilan relatif terhadap tebakan acak ($>0.85$) |
| **Regresi (Tahap 2)** | Root Mean Squared Error (RMSE)| $0.1872\text{ mm}$| Standar deviasi galat kuadrat intensitas hujan |
| | Mean Absolute Error (MAE) | $0.0945\text{ mm}$| Rerata selisih mutlak terhadap observasi AWS darat |
| | Koefisien Determinasi ($R^2$) | $\mathbf{0.9647}$ | $96,47\%$ variasi presipitasi terjelaskan model |
| | Mean Bias Error (MBE / Bias)| $-0.0017\text{ mm}$| Bebas dari bias penskalaan sistematis |
| | Nash-Sutcliffe Efficiency (NSE)| $\mathbf{0.9647}$ | Akurasi hidrologi model jauh melampaui rata-rata historis |
| | Kling-Gupta Efficiency (KGE)| $\mathbf{0.9725}$ | Keselarasan optimal korelasi, variabilitas, dan bias |
| | Pearson Correlation ($r$) | $\mathbf{0.9822}$ | Korelasi linier sangat kuat terhadap AWS Jerukagung |
