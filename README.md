# kurs-prediksi

Perbandingan algoritma **XGBoost** dan **LightGBM** pada prediksi kurs USD/IDR
(Close hari berikutnya), lengkap dengan aplikasi web Flask.

## Struktur

```
app.py                  aplikasi web (input, prediksi, perbandingan model)
src/
  config.py             path dan konstanta bersama
  preprocessing.py      pembersihan data mentah Yahoo Finance
  feature_engineering.py  lag feature, target Close_t+1, split 80/20 kronologis
  tune_model.py         pencarian hyperparameter (RandomizedSearchCV + TimeSeriesSplit)
  train_model.py        training dan evaluasi (Training, Validasi CV, Testing)
  evaluate.py           MAE, RMSE, MAPE, akurasi
  evaluasi_tiga_proses.py  file mandiri: metrik Training, Validasi (CV), Testing dalam satu script
data/                   usdidr_historis.csv (mentah), usdidr_clean.csv (bersih)
models/                 hasil training (tidak masuk git)
```

## Instalasi

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Urutan menjalankan

Semua script bisa dijalankan dari folder mana pun.

```bash
python src/preprocessing.py     # opsional, data/usdidr_clean.csv sudah tersedia
python src/tune_model.py        # opsional, default 50 iterasi x 5 fold (beberapa menit)
python src/train_model.py       # wajib: melatih model dan membuat models/metrics.json
python app.py                   # buka http://127.0.0.1:5000
```

Opsional, tanpa web: `python src/evaluasi_tiga_proses.py` menghitung tuning, Training,
Validasi (CV), dan Testing sekaligus dan menyimpan tabelnya ke `hasil_evaluasi.csv`
(`--n-iter 10` lebih singkat, `--no-tune` memakai parameter default). File ini berdiri
sendiri sehingga bisa dipakai di Google Colab; angkanya sama dengan pipeline di atas.

Tanpa `tune_model.py`, `train_model.py` memakai parameter default.
Mode debug Flask: `FLASK_DEBUG=1 python app.py`.

## Metodologi singkat

- Fitur: Open, High, Low, Close, Lag1, Lag2, Lag3. Target: Close hari berikutnya.
- Split kronologis 80% training / 20% testing (tanpa pengacakan).
- Pemilihan hyperparameter memakai `TimeSeriesSplit` (5 fold, gap 1) di dalam data
  training saja. Data testing tidak dipakai untuk tuning.
- Evaluasi ditampilkan per proses: Training, Validasi (hasil CV saat tuning), dan Testing.

## Metrik

| Metrik | Arti |
|---|---|
| MAE, RMSE, MAPE | Ukuran error (lebih kecil lebih baik) |
| Akurasi | 100% dikurangi MAPE |
| Akurasi dalam ±0,5% | Persentase prediksi yang meleset tidak lebih dari 0,5% |
| Akurasi arah | Persentase prediksi naik/turun yang benar dibanding Close hari ini |

## Catatan dan keterbatasan

- Model berbasis pohon tidak bisa mengekstrapolasi. Jika harga di data testing
  melewati rentang harga training (di dataset ini Close training maksimum 16.505,
  testing sampai 17.052), prediksi menempel di batas yang pernah dilihat model.
- Akurasi (100 - MAPE) hampir selalu di atas 98% untuk kurs harian, sehingga selisih
  antar model terlihat tipis dan tidak bisa berdiri sendiri sebagai bukti model bagus.
- Akurasi arah yang tinggi terutama berasal dari fitur Open/High/Low (posisi Close
  di dalam range harian), bukan dari lag. Ini kemungkinan mencerminkan karakter
  data Yahoo Finance, bukan prediktabilitas pasar yang sebenarnya.
- Model yang dimuat aplikasi web dilatih pada 80% data pertama (sampai 2021-05).
  Untuk memprediksi harga terkini, latih ulang memakai seluruh data.
- Interpolasi di preprocessing memakai nilai tetangga di masa depan; efeknya terbatas
  pada baris yang diperbaiki.
