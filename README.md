# Prediksi Sisa Umur Pakai Baterai Lithium-Ion Menggunakan Fuzzy Takagi-Sugeno Berbasis Fuzzy C-Means Teroptimasi LSE–PSO

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ReginaKirana/fuzzy-battery-life/blob/main/Prediksi_RUL_Baterai_Fuzzy.ipynb)

Proyek Besar Individu, Mata Kuliah Komputasi Lunak, Program Studi Informatika, Universitas Diponegoro.

**[Nama Lengkap] · [NIM]**

Sistem ini memprediksi *Remaining Useful Life* (RUL) baterai lithium-ion dari empat pengukuran per siklus. Alurnya:

1. **Fuzzy C-Means** menemukan tiga fase degradasi (Sehat, Menurun, Kritis).
2. Pusat dan sebaran cluster langsung membentuk fungsi keanggotaan Gaussian dan aturan **Fuzzy Takagi-Sugeno**.
3. **LSE** mengestimasi konsekuen aturan, dan **PSO** menyetel pusat serta lebar fungsi keanggotaan.

Semua algoritma inti ditulis dari nol dengan NumPy.

## Cara menjalankan

**Google Colab (paling mudah).** Klik badge *Open in Colab* di atas, lalu pilih *Runtime → Run all* (sekitar 6–8 menit).

**Komputer lokal.**

```bash
pip install -r requirements.txt
python experiment.py      # melatih & mengevaluasi semua model, ±4 menit
streamlit run app.py      # membuka GUI Battery Health Checker
```

## Isi repositori

| Berkas / folder | Isi |
|---|---|
| `Prediksi_RUL_Baterai_Fuzzy.ipynb` | Notebook utama (Colab): pengolahan data, clustering fuzzy, estimasi parameter, inferensi fuzzy, visualisasi & evaluasi |
| `fuzzy_core.py` | Filter Hampel, Fuzzy C-Means, indeks validitas (PC, PE, Xie-Beni), model TSK, LSE, PSO, metrik |
| `experiment.py` | Pipeline lengkap dengan 7-fold cross-validation per baterai; menyimpan `results/`, `figures/`, `model/` |
| `app.py` | GUI Streamlit: input pengguna, hasil clustering, fungsi keanggotaan, inferensi per aturan, keputusan akhir |
| `data/Battery_RUL.csv` | Dataset (14 sel NMC-LCO 18650, 15.064 siklus) |
| `model/` | Parameter model terlatih untuk GUI |
| `results/` | Tabel hasil (CSV, JSON) |
| `figures/` | Grafik hasil eksperimen |
| `gui_screenshots/` | Dokumentasi GUI |

## Hasil utama (7-fold cross-validation per baterai)

| Skenario | RMSE (siklus) | MAE | R² |
|---|---|---|---|
| S0 Parameter manual | 269,0 ± 13,0 | 235,0 | 0,303 |
| S1 FCM + LSE (orde-0) | 102,7 ± 6,2 | 87,1 | 0,898 |
| S2 FCM + LSE + PSO (orde-0) | 58,3 ± 12,9 | 47,0 | 0,966 |
| S3 FCM + LSE (orde-1) | 47,1 ± 15,6 | 36,0 | 0,977 |
| **S4 FCM + LSE + PSO (orde-1)** | **45,3 ± 14,3** | **35,4** | **0,979** |
| Regresi linear (pembanding) | 48,6 ± 13,3 | 37,9 | 0,976 |

## Dataset

Viñuales, I. (2022). *Battery remaining useful life (RUL)* [Dataset]. Kaggle.
https://www.kaggle.com/datasets/ignaciovinuales/battery-remaining-useful-life-rul
(data asli: Hawaii Natural Energy Institute). Dataset dirilis dengan lisensi **CC0: Public Domain**, sehingga boleh dibagikan ulang di repositori ini.
