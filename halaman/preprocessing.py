import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde
from sklearn.preprocessing import PowerTransformer, StandardScaler

from utils import (FITUR_NUMERIK, N_FITUR, WARNA_SAKIT, WARNA_SEHAT, fmt, kotak, muat_data,
                   ringkas_kualitas_data, siapkan_preprocessing, tata_letak_plotly)

st.title("Preprocessing")
st.caption("Berdasarkan hasil EDA: imputasi, Yeo-Johnson untuk fitur menceng, standardisasi untuk sisanya. Semuanya dilatih di data latih saja")

q = ringkas_kualitas_data()
P = siapkan_preprocessing()
Xtr, Xte, ytr, yte = P["Xtr"], P["Xte"], P["ytr"], P["yte"]
kol_na = ", ".join(f"{k}: {v}" for k, v in q["missing_per_kolom"].items())
imp_nama = "KNNImputer (k = 5)" if P["mar"] else "Imputasi median"
skew_txt = ", ".join(P["skew_cols"]) if P["skew_cols"] else "tidak ada"

t1, t2, t3, t4 = st.tabs(["Langkah cleaning", "Sebelum vs sesudah", "Transformasi", "Split & pipeline"])

with t1:
    tabel = pd.DataFrame([
        ("Split data", f"{len(Xtr)} latih : {len(Xte)} uji", "Split 80/20 stratified dilakukan PERTAMA", "Mencegah kebocoran data (masalah 1)"),
        ("Cek kolom ID", "Tidak ada kolom ID", "Tidak ada yang dibuang", "Rasio keunikan tertinggi hanya 0,02 (masalah 7)"),
        ("Cek duplikat", f"{q['duplikat']} baris duplikat", "Tidak ada yang dihapus", "Tiap pasien terhitung sekali"),
        ("Data kosong", f"{q['missing']} missing ({kol_na})", f"{imp_nama}, di-fit pada data latih",
         "Korelasi indikator-kosong lemah (MCAR), baris tidak dibuang" if not P["mar"] else "Ada indikasi MAR"),
        ("Fitur menceng", f"|skewness| > 1 pada: {skew_txt}", "Yeo-Johnson (PowerTransformer)", "Mengurangi ekor panjang (masalah 2)"),
        ("Fitur lainnya", f"{N_FITUR - len(P['skew_cols'])} fitur", "StandardScaler", "Menyamakan skala fitur"),
        ("Outlier", f"{q['outlier_baris']} baris (IQR, seluruh data)", "Dipertahankan", "Nilai klinis wajar dan membawa sinyal penyakit (masalah 10)"),
    ], columns=["Langkah", "Kondisi data", "Tindakan", "Alasan"])
    st.dataframe(tabel, width="stretch", hide_index=True)
    st.caption("Imputer, Yeo-Johnson, dan StandardScaler hanya mempelajari statistik dari data latih, lalu menerapkannya ke data uji.")

with t2:
    df = muat_data()
    c1, c2 = st.columns(2)
    with c1:
        kotak(f"<h3 style='margin:0'>{Xtr.shape[0]} x {Xtr.shape[1]}</h3>Data latih mentah, ada nilai kosong di {kol_na}", "sebelum", "SEBELUM")
        st.dataframe(Xtr.head(5), width="stretch")
    with c2:
        kotak(f"<h3 style='margin:0'>{P['Xtr_sc'].shape[0]} x {P['Xtr_sc'].shape[1]}</h3>Data latih setelah imputasi, Yeo-Johnson ({skew_txt}), dan StandardScaler",
              "sesudah", "SESUDAH")
        st.dataframe(pd.DataFrame(P["Xtr_sc"], columns=P["kolom_sc"], index=Xtr.index).head(5).round(3), width="stretch")
    a, b, c = st.columns(3)
    a.metric("Baris dibuang", 0)
    b.metric("Data latih : data uji", f"{len(Xtr)} : {len(Xte)}")
    c.metric("Fitur setelah transformasi", P["Xtr_sc"].shape[1])
    st.caption("Urutan kolom setelah transformasi: fitur ber-StandardScaler lebih dulu, lalu fitur ber-Yeo-Johnson.")

with t3:
    fitur = st.selectbox("Pilih fitur numerik", FITUR_NUMERIK, index=FITUR_NUMERIK.index("oldpeak") if "oldpeak" in FITUR_NUMERIK else 0)
    asli = P["Xtr_imp"][fitur]
    yj = fitur in P["skew_cols"]
    tr = (PowerTransformer(method="yeo-johnson") if yj else StandardScaler()).fit(asli.to_frame())
    baru = pd.Series(tr.transform(asli.to_frame()).ravel())
    nama_tr = "Yeo-Johnson" if yj else "StandardScaler"
    st.write(f"`{fitur}` memiliki skewness **{fmt(asli.skew(), 2)}** pada data latih, sehingga dikenai **{nama_tr}**."
             + (" Karena |skewness| > 1, fitur ini dianggap sangat menceng." if yj else " Fitur ini tidak cukup menceng sehingga hanya distandardisasi."))
    fig = go.Figure()
    for data, nama, warna in [(asli, f"Sebelum (skew {fmt(asli.skew(), 2)})", "#9aa0a6"),
                              (baru, f"Sesudah {nama_tr} (skew {fmt(baru.skew(), 2)})", "#1a73e8")]:
        xs = np.linspace(data.min(), data.max(), 200)
        fig.add_scatter(x=xs, y=gaussian_kde(data)(xs), name=nama, fill="tozeroy", line=dict(color=warna))
    fig.update_layout(yaxis_title="Kepadatan", xaxis_title=fitur)
    st.plotly_chart(tata_letak_plotly(fig, 340), width="stretch")
    a, b = st.columns(2)
    a.metric("Skewness sebelum / sesudah", f"{fmt(asli.skew(), 2)} / {fmt(baru.skew(), 2)}")
    b.metric("Mean / SD sesudah", f"{fmt(baru.mean(), 3)} / {fmt(baru.std(ddof=0), 3)}")
    st.caption("Yeo-Johnson mengubah bentuk sebaran (skewness berkurang), sedangkan StandardScaler hanya menggeser dan menyamakan skala.")

with t4:
    st.subheader("Alur modelling")
    a, b, c, d = st.columns(4)
    for kol, (j, ket, det) in zip([a, b, c, d], [
        ("1. Split 80/20", f"Stratified: {len(Xtr)} latih, {len(Xte)} uji", "random_state = 42, dilakukan paling awal."),
        ("2. Imputasi", imp_nama, "Di-fit pada data latih lalu diterapkan ke data uji."),
        ("3. Yeo-Johnson + Standard", f"ColumnTransformer: {len(P['skew_cols'])} fitur menceng, {N_FITUR - len(P['skew_cols'])} fitur lain", "Tanpa kebocoran dari data uji."),
        ("4. PCA (opsional)", f"{P['n_pca']} komponen (varians >= 90%)", "Dipakai pada set fitur kedua."),
    ]):
        with kol:
            with st.container(border=True):
                st.markdown(f"**{j}**")
                st.write(ket)
                st.caption(det)
    st.subheader("Komposisi kelas setelah split")
    kom = pd.DataFrame({"Data latih": ytr.value_counts().sort_index().values,
                        "Data uji": yte.value_counts().sort_index().values}, index=["Sehat (0)", "Sakit (1)"])
    st.dataframe(kom, width="stretch")
    st.caption("Stratified split menjaga proporsi kelas yang sama di data latih dan data uji.")
    kode_imp = "KNNImputer(n_neighbors=5)" if P["mar"] else "SimpleImputer(strategy='median')"
    st.code(
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n"
        f"imputer = {kode_imp}.fit(X_train)\n"
        "ct = ColumnTransformer([\n"
        f"    ('std', StandardScaler(), [c for c in X.columns if c not in {P['skew_cols']}]),\n"
        f"    ('yj',  PowerTransformer(method='yeo-johnson'), {P['skew_cols']}),\n"
        "]).fit(X_train_imputed)",
        language="python")
