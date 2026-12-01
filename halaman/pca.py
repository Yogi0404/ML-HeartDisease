import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from utils import N_FITUR, RANDOM_STATE, WARNA_SAKIT, WARNA_SEHAT, fmt, hitung_metrik, kotak, siapkan_preprocessing, tata_letak_plotly

st.title("Reduksi Dimensi (PCA)")
P = siapkan_preprocessing()
Xtr_sc, Xte_sc, ytr, yte = P["Xtr_sc"], P["Xte_sc"], P["ytr"], P["yte"]
st.caption(f"Jumlah komponen dipilih agar menjelaskan minimal 90% varians data latih ({N_FITUR} fitur menjadi {P['n_pca']} komponen)")

c1, c2, c3 = st.columns(3)
with c1:
    kotak("<b>Input sudah ditransformasi</b><br>PCA dipasang pada data latih yang sudah diimputasi, Yeo-Johnson, dan StandardScaler.", "info")
with c2:
    kotak("<b>Ambang 90% varians</b><br>Jumlah komponen = yang pertama kali mencapai varians kumulatif >= 0,90.", "info")
with c3:
    kotak("<b>Tanpa leakage</b><br>PCA hanya dipelajari dari data latih, lalu diterapkan ke data uji.", "info")

target = st.slider("Ambang varians yang dipertahankan", 0.80, 0.99, 0.90, 0.01, help="Default notebook: 90%")
kum = P["var_kum"]
n_komp = int(np.argmax(kum >= target) + 1)

a, b, c = st.columns(3)
a.metric("Fitur asli", N_FITUR)
b.metric("Komponen utama", n_komp, f"-{(1 - n_komp / N_FITUR) * 100:.0f}% dimensi", delta_color="off")
c.metric("Varians terjaga", f"{kum[n_komp - 1] * 100:.2f}%".replace(".", ","))

col_l, col_r = st.columns(2)
with col_l:
    pca_penuh = PCA().fit(Xtr_sc)
    fig = go.Figure()
    fig.add_bar(x=list(range(1, N_FITUR + 1)), y=pca_penuh.explained_variance_ratio_, name="Varians per komponen", marker_color="#adb5bd")
    fig.add_scatter(x=list(range(1, N_FITUR + 1)), y=kum, name="Varians kumulatif", mode="lines+markers", line=dict(color="#1a73e8"))
    fig.add_hline(y=target, line_dash="dash", line_color="#ea4335", annotation_text=f"ambang {target * 100:.0f}%")
    fig.add_vline(x=n_komp, line_dash="dash", line_color="#34a853")
    fig.update_layout(title=f"{n_komp} dari {N_FITUR} komponen menjelaskan >= {target * 100:.0f}% varians",
                      xaxis_title="Jumlah komponen", yaxis_title="Proporsi varians")
    st.plotly_chart(tata_letak_plotly(fig, 380), width="stretch")
with col_r:
    p2 = PCA(n_components=2).fit(Xtr_sc)
    Z = p2.transform(Xtr_sc)
    dd = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "Target": np.where(ytr.values == 1, "Sakit (1)", "Sehat (0)")})
    f2 = px.scatter(dd, x="PC1", y="PC2", color="Target", opacity=0.75,
                    color_discrete_map={"Sehat (0)": WARNA_SEHAT, "Sakit (1)": WARNA_SAKIT},
                    title=f"Proyeksi 2D data latih ({p2.explained_variance_ratio_.sum() * 100:.1f}% varians)".replace(".", ",", 1))
    st.plotly_chart(tata_letak_plotly(f2, 380), width="stretch")
st.caption("Proyeksi 2D hanya menjaga sebagian varians. Kelas terlihat cenderung terpisah namun masih saling tumpang tindih.")

st.header("Dampak PCA pada regresi logistik")
st.write(f"Regresi logistik **L-BFGS** dilatih pada **{N_FITUR} fitur** dan pada **{n_komp} komponen PCA**. "
         "Perbandingan lengkap dengan SGD ada di halaman Teknik Optimasi.")


@st.cache_data
def bandingkan(n):
    hasil = {}
    pca = PCA(n_components=n).fit(Xtr_sc)
    for nama, (a_, b_) in {"Semua fitur": (Xtr_sc, Xte_sc), "PCA": (pca.transform(Xtr_sc), pca.transform(Xte_sc))}.items():
        m = LogisticRegression(solver="lbfgs", max_iter=1000).fit(a_, ytr)
        met = hitung_metrik(yte, m.predict(b_), m.predict_proba(b_)[:, 1])
        met["Iterasi"] = int(np.ravel(m.n_iter_)[0])
        hasil[nama] = met
    return hasil


h = bandingkan(n_komp)
sf, pc = h["Semua fitur"], h["PCA"]
tabel = pd.DataFrame({
    "Metrik": ["Jumlah fitur", "Varians terjaga", "Akurasi", "Recall (sakit)", "ROC-AUC", "Log loss", "Iterasi L-BFGS"],
    f"Semua fitur ({N_FITUR})": [str(N_FITUR), "100%", fmt(sf["Akurasi"]), fmt(sf["Recall"]), fmt(sf["ROC-AUC"]), fmt(sf["Log Loss"]), str(sf["Iterasi"])],
    f"PCA ({n_komp} komponen)": [str(n_komp), f"{kum[n_komp - 1] * 100:.2f}%".replace(".", ","), fmt(pc["Akurasi"]), fmt(pc["Recall"]),
                                 fmt(pc["ROC-AUC"]), fmt(pc["Log Loss"]), str(pc["Iterasi"])],
})
st.dataframe(tabel, width="stretch", hide_index=True)

a, b, c = st.columns(3)
with a:
    kotak(f"<b>Dimensi turun {(1 - n_komp / N_FITUR) * 100:.0f}%</b><br>Akurasi {fmt(sf['Akurasi'])} menjadi {fmt(pc['Akurasi'])}, "
          f"recall {fmt(sf['Recall'])} menjadi {fmt(pc['Recall'])} (data uji {len(yte)} sampel).", "sesudah")
with b:
    kotak(f"<b>Iterasi {sf['Iterasi']} menjadi {pc['Iterasi']}</b><br>L-BFGS sudah cepat konvergen pada data sekecil ini, sehingga keuntungan kecepatan dari PCA kecil.", "info")
with c:
    kotak("<b>Komponen ortogonal</b><br>Korelasi antar fitur dihilangkan secara matematis. Pada data ini VIF sudah rendah, sehingga PCA bukan kebutuhan utama.", "sesudah")

with st.expander("Kontribusi fitur pada komponen utama (loading)"):
    pca_t = PCA(n_components=n_komp).fit(Xtr_sc)
    muat = pd.DataFrame(pca_t.components_.T, index=P["kolom_sc"], columns=[f"PC{i + 1}" for i in range(n_komp)])
    fl = px.imshow(muat.iloc[:, :5], color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", text_auto=".2f")
    st.plotly_chart(tata_letak_plotly(fl, 420), width="stretch")
    pc1 = muat["PC1"].abs().sort_values(ascending=False).head(4).index.tolist()
    st.caption(f"Lima komponen pertama. Fitur dengan kontribusi terbesar pada PC1: {', '.join(pc1)}.")
