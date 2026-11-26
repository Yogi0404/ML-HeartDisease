import pandas as pd
import streamlit as st

from utils import (FITUR_KATEGORIK, FITUR_NUMERIK, KETERANGAN, LABEL_KATEGORI, SEMUA_FITUR, WARNA_SAKIT,
                   WARNA_SEHAT, fmt, kotak, model_prediksi, siapkan_xy)

st.title("Prediksi Satu Pasien")
st.caption("Masukkan 13 data klinis pasien, lalu model memprediksi sehat (0) atau sakit jantung (1)")

X, y = siapkan_xy()
modelmodel = model_prediksi()

LANGKAH = {"age": 1.0, "trestbps": 1.0, "chol": 1.0, "thalach": 1.0, "oldpeak": 0.1}
FORMAT = {"age": "%.0f", "trestbps": "%.0f", "chol": "%.0f", "thalach": "%.0f", "oldpeak": "%.1f"}


def nilai_tengah(mask=None):
    """Median untuk fitur numerik, modus untuk fitur kategorik."""
    D = X if mask is None else X[mask]
    hasil = {f: float(D[f].median()) for f in FITUR_NUMERIK}
    hasil.update({f: int(D[f].mode().dropna().iloc[0]) for f in FITUR_KATEGORIK})
    return hasil


def isi(nilai):
    for f in SEMUA_FITUR:
        st.session_state[f"in_{f}"] = float(nilai[f]) if f in FITUR_NUMERIK else int(nilai[f])


if "in_age" not in st.session_state:
    isi(nilai_tengah())

st.subheader("1. Pilih model dan contoh data")
c1, c2 = st.columns([1.2, 1])
nama_model = c1.selectbox("Model", list(modelmodel.keys()), help="L-BFGS dengan semua fitur adalah model terpilih")
ambang = c2.slider("Ambang probabilitas sakit", 0.05, 0.95, 0.50, 0.05,
                   help="Menurunkan ambang (di bawah 0,5) menaikkan recall sakit dengan risiko lebih banyak false positive.")

b1, b2, b3, _ = st.columns([1, 1, 1, 2])
b1.button("Contoh sehat", on_click=lambda: isi(nilai_tengah(y == 0)), width="stretch")
b2.button("Contoh sakit", on_click=lambda: isi(nilai_tengah(y == 1)), width="stretch")
b3.button("Median semua", on_click=lambda: isi(nilai_tengah()), width="stretch")
st.caption("Tombol mengisi semua kolom dengan median (fitur numerik) dan modus (fitur kategorik) dari kelas yang dipilih. "
           "Nilai bisa diubah manual di bawah.")

st.subheader("2. Data klinis pasien")
tab_num, tab_kat = st.tabs(["Pengukuran numerik", "Pemeriksaan dan gejala"])
with tab_num:
    kol = st.columns(5)
    for i, f in enumerate(FITUR_NUMERIK):
        lo, hi = float(X[f].min()), float(X[f].max())
        kol[i % 5].number_input(f, min_value=0.0, step=LANGKAH[f], format=FORMAT[f], key=f"in_{f}",
                                help=f"{KETERANGAN[f]}. Rentang di dataset: {lo:.5g} sampai {hi:.5g}")
with tab_kat:
    kol = st.columns(4)
    for i, f in enumerate(FITUR_KATEGORIK):
        kol[i % 4].selectbox(f, list(LABEL_KATEGORI[f].keys()), format_func=lambda v, f=f: LABEL_KATEGORI[f][v],
                             key=f"in_{f}", help=KETERANGAN[f])

baris = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in SEMUA_FITUR}])
luar = [f for f in FITUR_NUMERIK if not (X[f].min() <= baris.at[0, f] <= X[f].max())]
if luar:
    st.warning(f"{len(luar)} nilai berada di luar rentang data latih ({', '.join(luar)}). "
               "Prediksi bisa kurang andal.", icon=":material/warning:")

st.subheader("3. Hasil prediksi")
if st.button("Prediksi", type="primary"):
    m = modelmodel[nama_model]
    p_sakit = float(m.predict_proba(baris)[0, 1])
    sakit = p_sakit >= ambang
    a, b = st.columns([1, 1.4])
    with a:
        if sakit:
            kotak(f"<h2 style='margin:0;color:{WARNA_SAKIT}'>SAKIT JANTUNG (1)</h2>Probabilitas sakit {fmt(p_sakit * 100, 1)}%", "sebelum", "HASIL")
        else:
            kotak(f"<h2 style='margin:0;color:{WARNA_SEHAT}'>SEHAT (0)</h2>Probabilitas sakit {fmt(p_sakit * 100, 1)}%", "sesudah", "HASIL")
    with b:
        st.progress(p_sakit, text=f"Probabilitas sakit {fmt(p_sakit * 100, 1)}% (ambang {fmt(ambang * 100, 0)}%)")
        st.caption(f"Model: {nama_model}")
    banding = pd.DataFrame({"Input": baris.loc[0, FITUR_NUMERIK], "Median sehat": X.loc[y == 0, FITUR_NUMERIK].median(),
                            "Median sakit": X.loc[y == 1, FITUR_NUMERIK].median()})
    st.markdown("**Perbandingan 5 fitur numerik dengan median tiap kelas**")
    st.dataframe(banding.style.format("{:.2f}"), width="stretch")
    st.info("Hasil ini murni prediksi model akademik dan bukan diagnosis klinis. Konsultasikan dengan tenaga medis.", icon=":material/info:")
