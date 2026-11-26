import streamlit as st

from utils import N_FITUR, fmt, jalankan_optimasi, kotak, ringkas_kualitas_data, siapkan_preprocessing

st.title("Kesimpulan & Saran")

P = siapkan_preprocessing()
q = ringkas_kualitas_data()
df = jalankan_optimasi()["df"]
semua = df[df["Fitur"].str.startswith("Semua")].set_index("Algoritma")
pca_df = df[df["Fitur"].str.startswith("PCA")].set_index("Algoritma")
s, l = semua.loc["SGD"], semua.loc["L-BFGS"]
ps, pl = pca_df.loc["SGD"], pca_df.loc["L-BFGS"]
n_sakit_uji = int(l["FN"] + l["TP"])
n_uji = len(P["yte"])
unggul = [n for n, ok in [("akurasi", l["Akurasi"] > s["Akurasi"]), ("ROC-AUC", l["ROC-AUC"] > s["ROC-AUC"]),
                          ("log loss", l["Log Loss"] < s["Log Loss"]), ("iterasi", l["Iterasi"] < s["Iterasi"])] if ok]
arah_recall = ("lebih tinggi" if s["Recall"] > l["Recall"] else "lebih rendah" if s["Recall"] < l["Recall"] else "sama")
skew_txt = ", ".join(P["skew_cols"]) if P["skew_cols"] else "tidak ada"

st.header("Kesimpulan")
c1, c2 = st.columns(2)
with c1:
    kotak(f"<b>1. L-BFGS vs SGD (semua fitur)</b><br>Iterasi: SGD {int(s['Iterasi'])} vs L-BFGS {int(l['Iterasi'])}. "
          f"Log loss: SGD {fmt(s['Log Loss'])} vs L-BFGS {fmt(l['Log Loss'])}. "
          f"Recall: SGD {fmt(s['Recall'])} vs L-BFGS {fmt(l['Recall'])} (recall SGD {arah_recall}). "
          f"L-BFGS unggul pada {len(unggul)} dari 4 ukuran ({', '.join(unggul) if unggul else 'tidak ada'}).", "sesudah")
    kotak(f"<b>3. PCA</b><br>{P['n_pca']} komponen (dari {N_FITUR} fitur) menjelaskan >= 90% varians. "
          f"Dengan L-BFGS, akurasi {fmt(l['Akurasi'])} menjadi {fmt(pl['Akurasi'])} dan recall {fmt(l['Recall'])} menjadi {fmt(pl['Recall'])}. "
          "Karena multikolinearitas memang rendah, PCA tidak memberi keuntungan besar.", "sesudah")
with c2:
    kotak(f"<b>2. Diagnosis 10 masalah EDA</b><br>Temuan yang berdampak: fitur menceng ({skew_txt}) ditangani Yeo-Johnson; "
          f"{q['missing']} nilai kosong diimputasi ({'median' if not P['mar'] else 'KNN'}); outlier dipertahankan karena valid; "
          "tidak ada kolom ID dan multikolinearitas tidak parah.", "sesudah")
    kotak(f"<b>4. Catatan data uji</b><br>Data uji hanya {n_uji} sampel ({n_sakit_uji} pasien sakit), sehingga selisih kecil antar model belum bermakna.", "info")
kotak(f"<b>Alur tanpa kebocoran</b><br>{q['baris']} baris, split 80/20 stratified dilakukan pertama, lalu seluruh imputasi, transformasi, dan PCA hanya dipelajari dari data latih.", "info")

st.header("Keterbatasan dan saran lanjutan")
a, b = st.columns(2)
with a:
    st.subheader("Keterbatasan")
    st.markdown(
        f"- Data uji hanya {n_uji} sampel; satu kasus sakit mengubah recall sekitar {fmt(100 / n_sakit_uji, 1)} poin.\n"
        "- Evaluasi memakai satu kali split, sehingga hasil bisa berubah pada pembagian lain.\n"
        "- SGD bersifat stokastik: iterasi dan metriknya dapat berbeda antar versi library atau lingkungan, terutama pada fitur PCA.\n"
        "- Hanya satu keluarga model (regresi logistik), sehingga belum dibandingkan dengan model non-linear.\n"
        "- Data hanya dari satu rumah sakit (Cleveland); hasil bersifat akademik dan bukan alat diagnosis klinis.")
with b:
    st.subheader("Saran")
    st.markdown(
        "- Gunakan repeated atau nested cross-validation untuk estimasi yang lebih stabil.\n"
        "- Turunkan ambang probabilitas (di bawah 0,5) bila recall sakit ingin dinaikkan.\n"
        "- Coba SGD dengan pengaturan lebih lengkap (learning rate, regularisasi, beberapa random_state).\n"
        "- Bandingkan dengan model non-linear dan gabungkan data Heart Disease UCI lain agar sampel lebih besar.")
st.warning("Website ini untuk keperluan pembelajaran dan bukan pengganti diagnosis tenaga medis.", icon=":material/warning:")
