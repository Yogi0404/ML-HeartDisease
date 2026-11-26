import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, shapiro
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import PowerTransformer

from utils import (FITUR_KATEGORIK, FITUR_NUMERIK, RANDOM_STATE, WARNA_NETRAL, WARNA_SAKIT, WARNA_SEHAT,
                   fmt, kotak, ringkas_kualitas_data, siapkan_preprocessing, siapkan_xy, tata_letak_plotly,
                   vif_notebook)

st.title("Eksplorasi Data (EDA)")
X, y = siapkan_xy()
q = ringkas_kualitas_data()
P = siapkan_preprocessing()
Xtr, ytr, Xi = P["Xtr"], P["ytr"], P["Xtr_imp"]
LABEL = np.where(y == 1, "Sakit (1)", "Sehat (0)")
PETA_WARNA = {"Sehat (0)": WARNA_SEHAT, "Sakit (1)": WARNA_SAKIT}
BIRU, ABU = "#1a73e8", "#9aa0a6"

# ------------------------------------------------------------------ kualitas data
st.header("Pemeriksaan kualitas data mentah")
a, b, c, d = st.columns(4)
a.metric("Baris duplikat", q["duplikat"])
b.metric("Anomali fisik", q["anomali"], help="Nilai <= 0 pada age, trestbps, chol, thalach")
kol_na = ", ".join(f"{k}: {v}" for k, v in q["missing_per_kolom"].items())
c.metric("Data kosong (missing)", q["missing"], help=f"Tersebar di {q['missing_baris']} baris ({kol_na})")
d.metric("Rasio sehat : sakit", f"{fmt(q['rasio'], 2)} : 1", help="Kelas hampir seimbang")
st.caption(f"Nilai kosong hanya ada pada {kol_na} ({q['missing_baris']} dari {q['baris']} baris). "
           "Pada bagian di bawah, seluruh diagnosis memakai **data latih saja** (sesuai masalah 1).")

# ------------------------------------------------------------------ jelajah interaktif
st.header("Jelajah fitur")
tabA, tabB = st.tabs(["Distribusi per target", "Korelasi antar fitur"])
with tabA:
    fitur = st.selectbox("Pilih fitur", list(X.columns), index=list(X.columns).index("thalach"))
    dd = X[[fitur]].copy()
    dd["Target"] = LABEL
    c1, c2 = st.columns(2)
    if fitur in FITUR_KATEGORIK:
        hit = dd.dropna().groupby([fitur, "Target"]).size().reset_index(name="Jumlah")
        f1 = px.bar(hit, x=fitur, y="Jumlah", color="Target", barmode="group", color_discrete_map=PETA_WARNA)
        f1.update_xaxes(type="category")
        c1.plotly_chart(tata_letak_plotly(f1, 340), width="stretch")
        rate = X[[fitur]].assign(t=y).dropna().groupby(fitur)["t"].mean().mul(100).reset_index()
        f2 = px.bar(rate, x=fitur, y="t", labels={"t": "% sakit"}, color_discrete_sequence=[WARNA_SAKIT])
        f2.update_xaxes(type="category")
        c2.plotly_chart(tata_letak_plotly(f2, 340), width="stretch")
        st.caption(f"Kiri: jumlah pasien tiap nilai {fitur}. Kanan: persentase pasien sakit pada tiap nilai.")
    else:
        f1 = px.histogram(dd, x=fitur, color="Target", barmode="overlay", opacity=0.65, nbins=30, color_discrete_map=PETA_WARNA)
        c1.plotly_chart(tata_letak_plotly(f1, 340), width="stretch")
        f2 = px.box(dd, x="Target", y=fitur, color="Target", color_discrete_map=PETA_WARNA)
        c2.plotly_chart(tata_letak_plotly(f2, 340), width="stretch")
        st.caption(f"Skewness {fitur} (seluruh data): {fmt(X[fitur].skew(), 3)}")
with tabB:
    cm = Xi.corr()
    fig = px.imshow(cm, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", text_auto=".1f")
    st.plotly_chart(tata_letak_plotly(fig, 560), width="stretch")
    atas = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)).stack()
    terkuat = atas.abs().idxmax()
    st.caption(f"Data latih (setelah imputasi). Ada {int((atas.abs() > 0.5).sum())} pasangan fitur dengan |korelasi| > 0,5. "
               f"Pasangan terkuat: {terkuat[0]} dan {terkuat[1]} (r = {fmt(atas[terkuat], 2)}).")

# ------------------------------------------------------------------ 10 masalah kritis
st.header("10 masalah kritis EDA")
st.write("Urutan: (1) data leakage, (2) skewness ekstrem, (3) missing value non-random, (4) multikolinearitas, "
         "(5) class imbalance, (6) korelasi non-linear, (7) fitur ID unik, (8) masking effect outlier, "
         "(9) multimodalitas, (10) outlier valid. Diagnosis memakai **data latih saja**.")


def sebelum_sesudah(sebelum, sesudah):
    c1, c2 = st.columns(2)
    with c1:
        kotak(sebelum, "sebelum", "SEBELUM")
    with c2:
        kotak(sesudah, "sesudah", "SESUDAH")


def persen(v, d=0):
    return f"{v * 100:.{d}f}%".replace(".", ",")


g1, g2, g3 = st.tabs(["Masalah 1-4: Kebocoran, skewness, missing, VIF",
                      "Masalah 5-7: Imbalance, korelasi, ID",
                      "Masalah 8-10: Outlier & subpopulasi"])

# ============================================================ 1-4
with g1:
    st.subheader("1. Data leakage")
    kotak(f"Split dilakukan <b>pertama</b> (80/20 stratified): <b>{len(Xtr)}</b> latih dan <b>{len(P['Xte'])}</b> uji. "
          "Semua statistik dan transformasi (imputer, Yeo-Johnson, scaler, PCA) hanya dipelajari dari data latih, "
          "lalu diterapkan ke data uji.", "sesudah", "TEMUAN")

    st.subheader("2. Skewness ekstrem")
    skew = P["skew"]
    st.dataframe(skew.to_frame("skewness").T, width="stretch")
    sc = P["skew_cols"]
    if sc:
        yj = PowerTransformer(method="yeo-johnson").fit(Xi[sc])
        sesudah = pd.DataFrame(yj.transform(Xi[sc]), columns=sc)
        kotak(f"Fitur dengan |skewness| > 1 (sangat menceng): <b>{', '.join(sc)}</b>. Fitur ini ditransformasi dengan <b>Yeo-Johnson</b>.", "info", "TEMUAN")
        fig = make_subplots(rows=1, cols=len(sc), subplot_titles=[f"{c}: skew berkurang setelah Yeo-Johnson" for c in sc])
        for i, c in enumerate(sc, 1):
            for data, nama, warna in [(Xi[c], f"Sebelum (skew {fmt(Xi[c].skew(), 2)})", ABU),
                                      (sesudah[c], f"Sesudah (skew {fmt(sesudah[c].skew(), 2)})", BIRU)]:
                xs = np.linspace(data.min(), data.max(), 200)
                fig.add_scatter(x=xs, y=gaussian_kde(data)(xs), name=nama, fill="tozeroy", line=dict(color=warna), row=1, col=i)
        st.plotly_chart(tata_letak_plotly(fig, 330), width="stretch")
    else:
        st.info("Tidak ada fitur dengan |skewness| > 1.")

    st.subheader("3. Missing value non-random")
    pct = X.isna().any(axis=1).mean()
    st.write(f"Missing value: {kol_na} ({persen(pct, 1)} baris terdampak pada seluruh data).")
    tm = pd.DataFrame([{"Kolom kosong": c, "Korelasi maks. indikator-kosong": v[0], "Dengan fitur": v[1]}
                       for c, v in P["maks"].items()])
    st.dataframe(tm.style.format({"Korelasi maks. indikator-kosong": "{:.2f}"}), width="stretch", hide_index=True)
    if P["mar"]:
        kotak("Ada korelasi kuat (> 0,3): indikasi <b>MAR</b>, sehingga dipakai <b>KNNImputer</b>.", "info", "KEPUTUSAN")
    else:
        kotak("Tidak ada korelasi kuat (indikasi <b>MCAR</b>). Dipakai <b>imputasi median</b>, bukan <code>dropna</code>, "
              "agar tidak membuang baris pada data yang hanya berjumlah 303.", "sesudah", "KEPUTUSAN")

    st.subheader("4. Multikolinearitas")
    vif = vif_notebook(Xi)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fh = px.imshow(Xi.corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", text_auto=".1f",
                       title="Korelasi antar fitur")
        fh.update_layout(coloraxis_showscale=False)
        st.plotly_chart(tata_letak_plotly(fh, 460), width="stretch")
    with c2:
        fv = go.Figure(go.Bar(x=vif.values, y=vif.index, orientation="h", marker_color=BIRU))
        fv.add_vline(x=5, line_dash="dash", line_color="#ea4335", annotation_text="batas VIF = 5")
        fv.update_layout(title=f"VIF maksimum {vif.max():.1f}")
        st.plotly_chart(tata_letak_plotly(fv, 460), width="stretch")
    lebih = vif[vif > 5].round(1).to_dict()
    kotak("VIF > 5: " + (str(lebih) if lebih else "tidak ada, sehingga multikolinearitas tidak parah (PCA tetap dipakai pada bagian reduksi dimensi)."),
          "sesudah" if not lebih else "sebelum", "TEMUAN")

# ============================================================ 5-7
with g2:
    st.subheader("5. Class imbalance")
    n_s, n_k = int((ytr == 0).sum()), int((ytr == 1).sum())
    rasio = max(n_s, n_k) / min(n_s, n_k)
    c1, c2 = st.columns([1, 1.4])
    c1.metric("Imbalance ratio (data latih)", f"{fmt(rasio, 2)} : 1")
    c1.metric("Sehat / Sakit", f"{n_s} / {n_k}")
    fb = px.bar(pd.DataFrame({"Kelas": ["Sehat (0)", "Sakit (1)"], "Jumlah": [n_s, n_k]}), x="Kelas", y="Jumlah",
                color="Kelas", color_discrete_map=PETA_WARNA, text="Jumlah")
    fb.update_layout(showlegend=False)
    c2.plotly_chart(tata_letak_plotly(fb, 280), width="stretch")
    kotak(f"Rasio {fmt(rasio, 2)} : 1 ({'akurasi masih valid' if rasio < 4 else 'pakai PR-AUC / F1'}); split sudah stratified.",
          "sesudah", "TEMUAN")

    st.subheader("6. Korelasi non-linear")
    yt = ytr.reset_index(drop=True)
    pearson = Xi.corrwith(yt)
    spearman = Xi.corrwith(yt, method="spearman")
    mi = pd.Series(mutual_info_classif(Xi, ytr, random_state=RANDOM_STATE), index=Xi.columns)
    tabel = pd.DataFrame({"Pearson |r|": pearson.abs(), "Spearman |rho|": spearman.abs(), "Mutual Info": mi}).sort_values("Mutual Info")
    fk = go.Figure()
    for kol, warna in zip(tabel.columns, [ABU, "#34a853", BIRU]):
        fk.add_bar(y=tabel.index, x=tabel[kol], name=kol, orientation="h", marker_color=warna)
    fk.update_layout(barmode="group", title="Hubungan fitur-target: tiga ukuran", xaxis_title="Kekuatan hubungan")
    st.plotly_chart(tata_letak_plotly(fk, 640), width="stretch")
    beda = tabel[(tabel["Mutual Info"] > 0.05) & (tabel["Pearson |r|"] < 0.1)].index.tolist()
    kotak("Fitur dengan MI tinggi tetapi Pearson rendah (indikasi non-linear): "
          + (f"<b>{', '.join(beda)}</b>" if beda else "tidak ada") + ".", "info", "TEMUAN")
    with st.expander("Tabel nilai"):
        st.dataframe(tabel.sort_values("Mutual Info", ascending=False).style.format("{:.3f}"), width="stretch")

    st.subheader("7. Fitur ID unik")
    uniq = (Xtr[FITUR_KATEGORIK].nunique() / len(Xtr)).sort_values(ascending=False)
    st.dataframe(uniq.to_frame("Rasio keunikan").T.style.format("{:.2f}"), width="stretch")
    kotak(f"Rasio keunikan tertinggi (fitur kategorik): <b>{uniq.index[0]} = {fmt(uniq.iloc[0], 2)}</b> "
          f"(mendekati 1,0 baru dicurigai ID) &rarr; "
          + ("ada kolom ID" if uniq.iloc[0] > 0.95 else "tidak ada kolom ID, tidak ada yang di-drop") + ".",
          "sesudah" if uniq.iloc[0] <= 0.95 else "sebelum", "TEMUAN")

# ============================================================ 8-10
with g3:
    st.subheader("8. Masking effect outlier")
    hasil = []
    out_iqr = {}
    for c in FITUR_NUMERIK:
        v = Xtr[c]
        z = ((v - v.mean()).abs() / v.std()) > 3
        mad = (v - v.median()).abs().median()
        mz = (0.6745 * (v - v.median()).abs() / mad) > 3.5
        q1, q3 = v.quantile([0.25, 0.75]); i = q3 - q1
        iqr_out = (v < q1 - 1.5 * i) | (v > q3 + 1.5 * i)
        out_iqr[c] = iqr_out
        hasil.append({"fitur": c, "Shapiro p": round(shapiro(v)[1], 4), "mean/median": round(v.mean() / v.median(), 2),
                      "Z-score": int(z.sum()), "Modified Z": int(mz.sum()), "IQR": int(iqr_out.sum())})
    hasil = pd.DataFrame(hasil).set_index("fitur")
    st.write("Jumlah outlier per metode (Z-score bisa tertutup atau kurang sensitif dibanding Modified Z dan IQR):")
    st.dataframe(hasil, width="stretch")
    tz, tmz, tiqr = hasil["Z-score"].sum(), hasil["Modified Z"].sum(), hasil["IQR"].sum()
    if tiqr > tz:
        kotak(f"Total outlier: Z-score <b>{tz}</b>, Modified Z <b>{tmz}</b>, IQR <b>{tiqr}</b>. "
              "Z-score mendeteksi paling sedikit karena mean dan SD ikut tertarik oleh outlier itu sendiri.", "sesudah", "TEMUAN")
    else:
        kotak(f"Total outlier: Z-score <b>{tz}</b>, Modified Z <b>{tmz}</b>, IQR <b>{tiqr}</b>. Pada data ini tidak tampak masking effect yang berarti.", "info", "TEMUAN")
    fz = go.Figure()
    for kol, warna in zip(["Z-score", "Modified Z", "IQR"], [ABU, "#34a853", BIRU]):
        fz.add_bar(x=hasil.index, y=hasil[kol], name=kol, marker_color=warna)
    fz.update_layout(barmode="group", title="Jumlah outlier per metode dan fitur")
    st.plotly_chart(tata_letak_plotly(fz, 300), width="stretch")

    st.subheader("9. Multimodalitas")
    dd = Xtr.assign(Kelas=ytr.map({0: "Sehat (0)", 1: "Sakit (1)"}))
    fm = make_subplots(rows=1, cols=len(FITUR_NUMERIK), subplot_titles=[""] * len(FITUR_NUMERIK))
    judul, multi = [], []
    for i, c in enumerate(FITUR_NUMERIK, 1):
        xs = np.linspace(Xtr[c].min(), Xtr[c].max(), 200)
        puncak = len(find_peaks(gaussian_kde(Xtr[c])(xs))[0])
        judul.append(f"{c}: {puncak} puncak")
        if puncak > 1:
            multi.append(c)
        for kls, warna in PETA_WARNA.items():
            v = dd.loc[dd["Kelas"] == kls, c]
            fm.add_scatter(x=xs, y=gaussian_kde(v)(xs), name=kls, fill="tozeroy", line=dict(color=warna),
                           showlegend=(i == 1), legendgroup=kls, row=1, col=i)
    for ann, j in zip(fm.layout.annotations, judul):
        ann.text = j
    st.plotly_chart(tata_letak_plotly(fm, 300), width="stretch")
    kotak("Fitur dengan lebih dari satu puncak (KDE): " + (f"<b>{', '.join(multi)}</b>, pertimbangkan binning / GMM." if multi
          else "tidak ada. Setiap fitur hanya memiliki 1 puncak, sehingga tidak ada subpopulasi tersembunyi.") + " Kurva dipisah per kelas.",
          "info", "TEMUAN")

    st.subheader("10. Outlier valid")
    out_any = pd.concat(out_iqr.values(), axis=1).any(axis=1)
    p_out, p_all = ytr[out_any].mean(), ytr.mean()
    sebelum_sesudah(
        f"Baris yang mengandung outlier (aturan IQR) berjumlah <b>{int(out_any.sum())}</b> dari {len(Xtr)} baris latih.",
        f"Proporsi sakit di baris outlier: <b>{persen(p_out)}</b> vs keseluruhan <b>{persen(p_all)}</b>.")
    kotak("Keputusan: outlier <b>dipertahankan</b> (nilai klinis wajar, bisa membawa sinyal penyakit). "
          "Dampaknya dikurangi oleh transformasi Yeo-Johnson dan standardisasi.", "sesudah", "KEPUTUSAN")
    st.caption(f"Jumlah baris outlier hanya {int(out_any.sum())}, sehingga persentase ini rentan berubah dan dibaca sebagai indikasi, bukan bukti kuat.")
    fo = px.box(Xtr[FITUR_NUMERIK].assign(Kelas=ytr.map({0: "Sehat (0)", 1: "Sakit (1)"})).melt(id_vars="Kelas"),
                x="Kelas", y="value", color="Kelas", facet_col="variable", color_discrete_map=PETA_WARNA, points="outliers")
    fo.update_yaxes(matches=None, showticklabels=True, title="")
    fo.update_xaxes(title="", showticklabels=False)
    fo.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(tata_letak_plotly(fo, 340), width="stretch")
