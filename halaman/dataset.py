import pandas as pd
import plotly.express as px
import streamlit as st
from utils import (FITUR_KATEGORIK, FITUR_NUMERIK, KETERANGAN, N_FITUR, WARNA_SAKIT, WARNA_SEHAT, fmt, kotak,
                   muat_data, ringkas_kualitas_data, tata_letak_plotly)

st.title("Tentang Dataset")
st.caption("Heart Disease, Cleveland Clinic Foundation (UCI Machine Learning Repository)")

df = muat_data()
q = ringkas_kualitas_data()

t1, t2, t3, t4 = st.tabs(["Latar belakang", "Struktur fitur", "Data mentah", "Distribusi target"])

with t1:
    c1, c2, c3 = st.columns(3)
    with c1:
        kotak("Dataset berisi hasil pemeriksaan klinis pasien yang dirujuk untuk angiografi jantung di Cleveland Clinic. "
              "Ciri seperti usia, tipe nyeri dada, detak jantung maksimum, dan hasil EKG membantu memperkirakan ada tidaknya penyakit jantung.",
              "info", "LATAR BELAKANG")
    with c2:
        kotak(f"Membangun model klasifikasi biner (sehat 0 / sakit jantung 1) dari {N_FITUR} data klinis pasien. Kesalahan tidak setara: "
              "pasien sakit yang terprediksi sehat (false negative) lebih berbahaya daripada sebaliknya.",
              "info", "MASALAH")
    with c3:
        kotak("Mendiagnosis 10 masalah kritis pada data, mereduksi dimensi dengan PCA, lalu membandingkan algoritma optimasi "
              "L-BFGS (terpilih) dan SGD (pembanding) pada regresi logistik.", "info", "TUJUAN")
    st.markdown("**Pertanyaan utama:** pada regresi logistik, algoritma optimasi mana (L-BFGS atau SGD) yang lebih efisien dan akurat, "
                "dengan semua fitur maupun dengan fitur hasil PCA?")

with t2:
    st.write(f"Ada **{N_FITUR} fitur klinis**: {len(FITUR_NUMERIK)} fitur numerik kontinu "
             f"({', '.join(f'`{c}`' for c in FITUR_NUMERIK)}) dan {len(FITUR_KATEGORIK)} fitur kategorik/ordinal "
             f"({', '.join(f'`{c}`' for c in FITUR_KATEGORIK)}) yang sudah dikodekan sebagai angka.")
    tabel = pd.DataFrame({
        "Jenis": ["Numerik" if c in FITUR_NUMERIK else "Kategorik" for c in KETERANGAN],
        "Arti": list(KETERANGAN.values()),
    }, index=list(KETERANGAN.keys()))
    tabel.index.name = "Fitur"
    st.dataframe(tabel, width="stretch")
    st.caption("Kolom lain: `target` (0 = sehat, 1 = sakit jantung). Pada data asli UCI, target berupa skala 0-4 "
               "yang diringkas menjadi biner (0 = tidak ada penyakit, 1-4 = ada penyakit).")

with t3:
    a, b, c = st.columns(3)
    a.metric("Baris (sampel)", q["baris"])
    b.metric("Kolom", q["kolom"])
    c.metric("Sel nilai fitur", f"{q['baris'] * N_FITUR:,}".replace(",", "."))
    st.markdown(f"**Kolom:** {N_FITUR} fitur klinis dan `target` (0 = sehat, 1 = sakit). Tidak ada kolom id pasien.")
    pilih = st.radio("Tampilkan", ["Semua", "Sehat (0)", "Sakit (1)"], horizontal=True)
    n = st.slider("Jumlah baris", 5, 50, 5)
    tampil = df if pilih == "Semua" else df[df["target"] == (0 if "Sehat" in pilih else 1)]
    st.dataframe(tampil.head(n), width="stretch", hide_index=True)
    st.caption("Tipe data: fitur numerik bertipe integer/float, `ca` dan `thal` bertipe float karena memuat nilai kosong.")
    with st.expander("Tipe data tiap kolom"):
        st.dataframe(df.dtypes.astype(str).rename("Tipe").to_frame(), width="stretch")
    with st.expander("Statistik deskriptif"):
        st.dataframe(df.describe().T, width="stretch")

with t4:
    cA, cB = st.columns([1, 1])
    dist = pd.DataFrame({"Target": [f"Sehat (0): {q['sehat']}", f"Sakit (1): {q['sakit']}"],
                         "Jumlah": [q["sehat"], q["sakit"]]})
    fig = px.pie(dist, names="Target", values="Jumlah", hole=0.5,
                 color="Target", color_discrete_sequence=[WARNA_SEHAT, WARNA_SAKIT])
    cA.plotly_chart(tata_letak_plotly(fig, 340), width="stretch")
    with cB:
        st.metric("Sehat", f"{q['sehat']} ({q['sehat'] / q['baris'] * 100:.1f}%)".replace(".", ","))
        st.metric("Sakit", f"{q['sakit']} ({q['sakit'] / q['baris'] * 100:.1f}%)".replace(".", ","))
        st.metric("Rasio sehat : sakit", f"{fmt(q['rasio'], 2)} : 1")
    st.caption("Kelas hampir seimbang, sehingga cukup ditangani dengan stratified split (tanpa SMOTE).")
