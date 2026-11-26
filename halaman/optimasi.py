import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils import KONFIGURASI, N_FITUR, WARNA_ALGO, fmt, jalankan_optimasi, kotak, siapkan_preprocessing, tata_letak_plotly

st.title("Teknik Optimasi")
st.caption("Regresi logistik yang sama, dioptimasi dengan dua algoritma berbeda: L-BFGS (terpilih) vs SGD (pembanding)")

P = siapkan_preprocessing()
O = jalankan_optimasi()
df, fitur_set = O["df"], O["fitur"]

t1, t2, t3 = st.tabs(["Latar belakang", "Skema perbandingan", "Hasil"])

with t1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Mengapa membandingkan algoritma optimasi?")
        st.markdown(
            "- Regresi logistik dilatih dengan **meminimalkan log loss**. Cara meminimalkannya bisa berbeda-beda.\n"
            "- Model dan data dibuat sama, sehingga selisih hasil berasal dari **algoritma optimasinya**.\n"
            f"- Perbandingan dilakukan pada dua set fitur: semua fitur ({N_FITUR}) dan hasil PCA ({P['n_pca']} komponen).\n"
            "- Ukuran yang dilihat: akurasi, recall sakit, ROC-AUC, log loss, dan jumlah iterasi sampai konvergen.")
    with c2:
        st.subheader("Dua algoritma")
        kotak("<b>L-BFGS (terpilih)</b><br>Metode quasi-Newton yang memakai perkiraan kelengkungan fungsi, deterministik, dan biasanya "
              "konvergen dalam iterasi yang sedikit pada data berukuran kecil sampai menengah.", "info")
        kotak("<b>SGD (pembanding)</b><br>Memperbarui bobot dengan gradien stokastik, bersifat acak (bergantung <code>random_state</code>) "
              "dan lebih sensitif pada skala fitur. Keunggulannya pada data yang sangat besar.", "info")

with t2:
    st.subheader("Konfigurasi")
    st.dataframe(KONFIGURASI, width="stretch", hide_index=True)
    st.subheader("Set fitur yang dibandingkan")
    a, b = st.columns(2)
    a.metric(fitur_set[0], f"{P['Xtr_sc'].shape[1]} fitur", help="Setelah imputasi, Yeo-Johnson, dan StandardScaler")
    b.metric(fitur_set[1], f"{P['n_pca']} komponen", help="Varians kumulatif >= 90% pada data latih")
    kotak(f"<b>2 algoritma x 2 set fitur = 4 pelatihan.</b> Split 80/20 stratified ({len(P['ytr'])} latih, {len(P['yte'])} uji); "
          "data uji hanya dipakai sekali untuk evaluasi.", "info")

with t3:
    st.subheader("Tabel hasil data uji")
    st.dataframe(df[["Fitur", "Algoritma", "Akurasi", "Recall", "ROC-AUC", "Log Loss", "Iterasi"]].style.format(
        {"Akurasi": "{:.4f}", "Recall": "{:.4f}", "ROC-AUC": "{:.4f}", "Log Loss": "{:.4f}"}), width="stretch", hide_index=True)

    metrik = ["Akurasi", "Recall", "ROC-AUC"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=fitur_set, shared_yaxes=True)
    for i, f in enumerate(fitur_set, 1):
        sub = df[df["Fitur"] == f].set_index("Algoritma")
        for algo in ["SGD", "L-BFGS"]:
            fig.add_bar(x=metrik, y=[sub.loc[algo, m] for m in metrik], name=algo, marker_color=WARNA_ALGO[algo],
                        text=[fmt(sub.loc[algo, m], 3) for m in metrik], showlegend=(i == 1), legendgroup=algo, row=1, col=i)
    fig.update_layout(barmode="group", title="Performa klasifikasi: SGD vs L-BFGS")
    fig.update_yaxes(range=[0, 1.1])
    st.plotly_chart(tata_letak_plotly(fig, 380), width="stretch")

    fig2 = make_subplots(rows=1, cols=2, subplot_titles=["Iterasi sampai konvergen (lebih kecil lebih baik)", "Log loss (lebih kecil lebih baik)"])
    for j, kol in enumerate(["Iterasi", "Log Loss"], 1):
        for algo in ["SGD", "L-BFGS"]:
            sub = df[df["Algoritma"] == algo]
            fig2.add_bar(x=sub["Fitur"], y=sub[kol], name=algo, marker_color=WARNA_ALGO[algo],
                         text=[f"{v:.2f}" if kol == "Log Loss" else f"{int(v)}" for v in sub[kol]],
                         showlegend=False, legendgroup=algo, row=1, col=j)
    fig2.update_layout(barmode="group", title="Efisiensi optimasi")
    st.plotly_chart(tata_letak_plotly(fig2, 360), width="stretch")

    # ---- temuan dinamis pada semua fitur
    sm = df[df["Fitur"] == fitur_set[0]].set_index("Algoritma")
    s, l = sm.loc["SGD"], sm.loc["L-BFGS"]
    unggul = [n for n, ok in [("akurasi", l["Akurasi"] > s["Akurasi"]), ("ROC-AUC", l["ROC-AUC"] > s["ROC-AUC"]),
                              ("log loss", l["Log Loss"] < s["Log Loss"]), ("iterasi", l["Iterasi"] < s["Iterasi"])] if ok]
    arah = "lebih tinggi" if s["Recall"] > l["Recall"] else ("lebih rendah" if s["Recall"] < l["Recall"] else "sama")
    st.subheader("Perbandingan pada semua fitur")
    a, b, c = st.columns(3)
    with a:
        kotak(f"<b>Iterasi</b><br>SGD <b>{int(s['Iterasi'])}</b> vs L-BFGS <b>{int(l['Iterasi'])}</b>.", "sesudah" if l["Iterasi"] < s["Iterasi"] else "info")
    with b:
        kotak(f"<b>Log loss</b><br>SGD <b>{fmt(s['Log Loss'])}</b> vs L-BFGS <b>{fmt(l['Log Loss'])}</b>.", "sesudah" if l["Log Loss"] < s["Log Loss"] else "info")
    with c:
        kotak(f"<b>Recall sakit</b><br>SGD <b>{fmt(s['Recall'])}</b> vs L-BFGS <b>{fmt(l['Recall'])}</b>. Recall SGD {arah} dibanding L-BFGS.",
              "sebelum" if s["Recall"] > l["Recall"] else "info")
    kotak(f"L-BFGS unggul pada <b>{len(unggul)}</b> dari 4 ukuran ({', '.join(unggul) if unggul else 'tidak ada'}). "
          "Ukuran log loss dan iterasi menunjukkan efisiensi optimasi, sedangkan recall perlu dibaca terpisah karena false negative paling berbahaya. "
          f"Data uji hanya {len(P['yte'])} sampel ({int(l['FN'] + l['TP'])} pasien sakit), sehingga selisih kecil belum bermakna.",
          "info", "CATATAN")
    st.caption("SGD bersifat stokastik: iterasi, log loss, dan metriknya dapat sedikit berbeda antar versi scikit-learn atau lingkungan, "
               "terutama pada fitur hasil PCA. L-BFGS deterministik sehingga hasilnya stabil.")
