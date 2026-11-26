# Prediksi Penyakit Jantung Heart Disease Cleveland (Streamlit)

Website hasil olah data `data/heart.csv` (303 pasien, 13 fitur klinis + target) yang mengikuti notebook
`ml_heart_disease.ipynb`: EDA 10 masalah kritis, preprocessing, PCA, dan optimasi regresi logistik
**L-BFGS (terpilih) vs SGD (pembanding)**.

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501.

## Struktur
- `app.py` navigasi (st.navigation), `utils.py` data, preprocessing, model, evaluasi, tema
- `halaman/` beranda, dataset, eda, preprocessing, pca, optimasi, modelling, prediksi, massal, kesimpulan
- `data/heart.csv` dataset

## Alur (sama dengan notebook)
1. Split 80/20 stratified (`random_state=42`) dilakukan pertama, semua diagnosis memakai data latih saja.
2. Imputasi (median bila missing acak, KNN bila tidak), Yeo-Johnson untuk fitur dengan |skewness| > 1, StandardScaler untuk sisanya.
3. PCA dengan jumlah komponen minimal 90% varians.
4. Regresi logistik: `LogisticRegression(solver="lbfgs")` vs `SGDClassifier(loss="log_loss")` pada semua fitur dan pada fitur PCA.

## Catatan
- Hasil L-BFGS deterministik dan sama dengan notebook. SGD bersifat stokastik sehingga iterasi dan metriknya bisa berbeda
  antar versi scikit-learn/lingkungan. Untuk mereproduksi baris SGD semua fitur seperti pada notebook awal, gunakan `scikit-learn==1.5.2`.
- Nama dan NIM penyusun yang tampil di website diatur di satu tempat: konstanta `PENYUSUN` di `utils.py`.

## Penyusun
| Nama | NIM |
|---|---|
| Yogi Firman Firdaus | 241011400458 |
| Dhasya Adrian Maulana | 241011400462 |
| Muhammad Furqan | 241011402893 |