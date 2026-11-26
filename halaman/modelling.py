import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score, roc_curve

from utils import (KONFIGURASI, N_FITUR, NAMA_ALGO, WARNA_ALGO, fmt, hitung_metrik, jalankan_optimasi, kotak,
                   siapkan_preprocessing, tata_letak_plotly, vif_notebook)

st.title("Modelling & Evaluasi")
st.caption("Regresi logistik dengan L-BFGS (terpilih) dan SGD (pembanding), pada semua fitur dan pada hasil PCA")

P = siapkan_preprocessing()
O = jalankan_optimasi()
df, fitur_set, simpan = O["df"], O["fitur"], O["simpan"]
yte = P["yte"]

t1, t2, t3, t4 = st.tabs(["Audit & keputusan", "Metrik evaluasi", "Hasil data uji", "Confusion matrix & ROC"])

with t1:
    vif = vif_notebook(P["Xtr_imp"])
    a, b, c, d = st.columns(4)
    a.metric("Rasio N/d", f"{fmt(len(P['Xtr']) / N_FITUR, 1)} : 1", help=f"{len(P['Xtr'])} sampel latih, {N_FITUR} fitur")
    b.metric("VIF maksimum", fmt(vif.max(), 2), help="Batas VIF = 5")
    c.metric("Fitur di-Yeo-Johnson", len(P["skew_cols"]), help=", ".join(P["skew_cols"]))
    d.metric("Komponen PCA", P["n_pca"], help="Varians >= 90%")
    st.subheader("Dari temuan EDA ke keputusan modelling")
    st.dataframe(pd.DataFrame([
        ("Skewness ekstrem", ", ".join(P["skew_cols"]) or "tidak ada", "Yeo-Johnson pada fitur tersebut, StandardScaler pada sisanya"),
        ("Missing value", "Korelasi indikator lemah (MCAR)" if not P["mar"] else "Indikasi MAR", "Imputasi median" if not P["mar"] else "KNNImputer"),
        ("Multikolinearitas", f"VIF maksimum {fmt(vif.max(), 2)}", "Tidak parah, regresi logistik aman; PCA tetap diuji sebagai pembanding"),
        ("Class imbalance", f"{fmt(max((P['ytr'] == 0).sum(), (P['ytr'] == 1).sum()) / min((P['ytr'] == 0).sum(), (P['ytr'] == 1).sum()), 2)} : 1", "Stratified split, akurasi masih valid"),
        ("Outlier", "Valid secara klinis", "Dipertahankan"),
    ], columns=["Temuan", "Kondisi", "Keputusan"]), width="stretch", hide_index=True)
    st.subheader("Konfigurasi model")
    st.dataframe(KONFIGURASI, width="stretch", hide_index=True)
    st.caption("Model yang dilatih sama (regresi logistik); yang dibandingkan adalah algoritma optimasinya.")

with t2:
    st.subheader("Confusion matrix dan rumus metrik")
    c1, c2 = st.columns([1, 1.5])
    with c1:
        st.markdown(
            "| | Prediksi: Sehat | Prediksi: Sakit |\n|---|---|---|\n"
            "| **Aktual: Sehat** | TN | FP |\n"
            "| **Aktual: Sakit** | **FN** (sakit terprediksi sehat) | TP |")
        st.caption("Kelas positif adalah sakit jantung (1). False negative adalah kesalahan paling berbahaya.")
    with c2:
        st.dataframe(pd.DataFrame([
            ("Akurasi", "(TP + TN) / (TP + TN + FP + FN)", "Proporsi prediksi benar"),
            ("Recall (sakit)", "TP / (TP + FN)", "Dari semua pasien sakit, berapa yang berhasil ditemukan"),
            ("ROC-AUC", "Luas di bawah kurva TPR vs FPR", "Daya pisah skor probabilitas pada semua ambang"),
            ("Log loss", "-rata-rata [y log p + (1-y) log(1-p)]", "Kualitas probabilitas; lebih kecil lebih baik"),
            ("Iterasi", "Jumlah iterasi optimasi", "Efisiensi sampai konvergen; lebih kecil lebih cepat"),
        ], columns=["Metrik", "Rumus", "Makna"]), width="stretch", hide_index=True)
    kotak("Recall kelas sakit dibaca bersama akurasi karena false negative paling berbahaya secara medis. "
          "Log loss melengkapi dengan menilai seberapa baik probabilitasnya, bukan hanya label akhirnya.", "info", "MENGAPA BANYAK METRIK?")

with t3:
    st.subheader(f"Hasil evaluasi pada data uji ({len(yte)} sampel)")
    tampil = df.set_index(["Fitur", "Algoritma"])[["Akurasi", "Recall", "ROC-AUC", "Log Loss", "Iterasi", "FN", "FP"]]
    st.dataframe(tampil.style.format({c: "{:.4f}" for c in ["Akurasi", "Recall", "ROC-AUC", "Log Loss"]}).highlight_max(
        subset=["Akurasi", "Recall", "ROC-AUC"], color="#b7e4c7").highlight_min(subset=["Log Loss", "Iterasi", "FN"], color="#b7e4c7"),
        width="stretch")
    st.caption("Sorotan hijau menandai nilai terbaik pada tiap kolom (seluruh baris). FN = false negative, FP = false positive.")
    terbaik_auc = df.loc[df["ROC-AUC"].idxmax()]
    terendah_ll = df.loc[df["Log Loss"].idxmin()]
    a, b = st.columns(2)
    with a:
        kotak(f"<b>ROC-AUC tertinggi</b><br>{terbaik_auc['Algoritma']} pada {terbaik_auc['Fitur']}: {fmt(terbaik_auc['ROC-AUC'])}.", "sesudah")
    with b:
        kotak(f"<b>Log loss terendah</b><br>{terendah_ll['Algoritma']} pada {terendah_ll['Fitur']}: {fmt(terendah_ll['Log Loss'])}.", "sesudah")
    st.caption(f"Data uji hanya {len(yte)} sampel, sehingga satu prediksi berbeda mengubah akurasi sekitar {fmt(100 / len(yte), 1)} poin.")

with t4:
    st.subheader("Confusion matrix")
    pilih_algo = st.radio("Algoritma", NAMA_ALGO[::-1], horizontal=True, help="L-BFGS adalah model terpilih")
    cols = st.columns(2)
    for kol, f in zip(cols, fitur_set):
        m = hitung_metrik(yte, simpan[(f, pilih_algo)][0])
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        fig = px.imshow(cm, text_auto=True, x=["Sehat", "Sakit"], y=["Sehat", "Sakit"], color_continuous_scale="Blues",
                        labels=dict(x="Prediksi", y="Aktual"), title=f"{pilih_algo}: {f}")
        fig.update_layout(coloraxis_showscale=False)
        with kol:
            st.plotly_chart(tata_letak_plotly(fig, 330), width="stretch")
            st.caption(f"{m['FN']} FN, {m['FP']} FP")
    st.caption("FN = sakit terprediksi sehat (paling berbahaya), FP = sehat terprediksi sakit.")

    st.subheader("Kurva ROC")
    fig = make_subplots(rows=1, cols=2, subplot_titles=fitur_set, shared_yaxes=True)
    for i, f in enumerate(fitur_set, 1):
        for algo in NAMA_ALGO:
            prob = simpan[(f, algo)][1]
            fpr, tpr, _ = roc_curve(yte, prob)
            fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=WARNA_ALGO[algo], width=3),
                            name=f"{algo} (AUC {fmt(roc_auc_score(yte, prob), 3)})" if i == 1 else None,
                            showlegend=False, row=1, col=i)
            fig.add_annotation(x=0.98, y=0.08 + 0.1 * NAMA_ALGO.index(algo), xref=f"x{i if i > 1 else ''}", yref=f"y{i if i > 1 else ''}",
                               text=f"{algo} (AUC {fmt(roc_auc_score(yte, prob), 3)})", showarrow=False, xanchor="right",
                               font=dict(color=WARNA_ALGO[algo]))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False, row=1, col=i)
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate", col=1)
    st.plotly_chart(tata_letak_plotly(fig, 420), width="stretch")
    st.caption("ROC-AUC dibaca bersama recall dan confusion matrix, bukan akurasi saja.")
