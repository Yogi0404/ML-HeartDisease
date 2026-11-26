import streamlit as st
from utils import (N_FITUR, PENYUSUN, fmt, hero, jalankan_optimasi, kotak, ringkas_kualitas_data,
                   siapkan_preprocessing)

hero("Prediksi Penyakit Jantung (Cleveland)",
     "EDA 10 masalah kritis, reduksi dimensi PCA, dan optimasi regresi logistik: L-BFGS (terpilih) vs SGD (pembanding)")

st.caption("Disusun oleh: " + " | ".join(f"**{nama}** ({nim})" for nama, nim in PENYUSUN))

q = ringkas_kualitas_data()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Sampel pasien", q["baris"])
k2.metric("Fitur klinis", N_FITUR)
k3.metric("Missing value", q["missing"])
k4.metric("Rasio sehat : sakit", f"{fmt(q['rasio'], 2)} : 1")

st.subheader("Tentang proyek")
st.write(
    "Tujuan proyek ini adalah membangun model klasifikasi biner (sehat / sakit jantung) dari 13 data klinis pasien. "
    "Alurnya: diagnosis 10 masalah kritis pada data, preprocessing berdasarkan hasil diagnosis, reduksi dimensi dengan PCA, "
    "lalu membandingkan dua algoritma optimasi (**L-BFGS** dan **SGD**) pada model yang sama, yaitu regresi logistik, "
    "dengan dua set fitur: semua fitur dan hasil PCA. Semua angka pada halaman dihitung langsung dari `heart.csv`."
)
kotak("Pada kasus penyakit jantung, <b>pasien sakit yang terlewat (false negative)</b> lebih berbahaya daripada pasien sehat "
      "yang terprediksi sakit. Karena itu <b>recall kelas sakit</b> dibaca bersama akurasi, ROC-AUC, dan log loss.",
      "info", "MASALAH UTAMA")

st.subheader("Alur website")
P = siapkan_preprocessing()
alur = [
    ("1. Dataset", "Profil data Heart Disease, struktur fitur, dan data mentah"),
    ("2. EDA", "10 masalah kritis, didiagnosis memakai data latih saja"),
    ("3. Preprocessing", "Imputasi, Yeo-Johnson, StandardScaler tanpa kebocoran"),
    ("4. PCA", f"{N_FITUR} fitur menjadi {P['n_pca']} komponen (varians >= 90%)"),
    ("5. Optimasi", "Regresi logistik: L-BFGS vs SGD pada dua set fitur"),
    ("6. Modelling", "Metrik, confusion matrix, dan kurva ROC"),
    ("7. Prediksi", "Coba model untuk satu pasien atau banyak pasien dari CSV"),
    ("8. Kesimpulan", "Temuan, keterbatasan, dan saran lanjutan"),
]
cols = st.columns(4)
for i, (j, d) in enumerate(alur):
    with cols[i % 4]:
        with st.container(border=True):
            st.markdown(f"**{j}**")
            st.caption(d)

st.subheader("Hasil utama (semua fitur)")
df = jalankan_optimasi()["df"]
semua = df[df["Fitur"].str.startswith("Semua")].set_index("Algoritma")
lb, sg = semua.loc["L-BFGS"], semua.loc["SGD"]
a, b, c, d = st.columns(4)
a.metric("Akurasi L-BFGS", fmt(lb["Akurasi"]), f"{(lb['Akurasi'] - sg['Akurasi']) * 100:+.2f} poin vs SGD".replace(".", ","))
b.metric("Recall sakit L-BFGS", fmt(lb["Recall"]), f"{(lb['Recall'] - sg['Recall']) * 100:+.2f} poin vs SGD".replace(".", ","))
c.metric("Log loss L-BFGS", fmt(lb["Log Loss"]), f"{lb['Log Loss'] - sg['Log Loss']:+.4f} vs SGD".replace(".", ","), delta_color="inverse")
d.metric("Iterasi L-BFGS", int(lb["Iterasi"]), f"{int(lb['Iterasi'] - sg['Iterasi']):+d} vs SGD", delta_color="inverse")
st.caption(f"Data uji hanya {len(P['yte'])} sampel, sehingga selisih kecil antar model belum bermakna.")

st.warning("Proyek ini bersifat akademik dan bukan alat diagnosis klinis.", icon=":material/warning:")
