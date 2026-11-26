"""
Fungsi bersama untuk website Klasifikasi Penyakit Jantung (Heart Disease, Cleveland) - Streamlit.
Berisi: tema, pemuatan data, definisi model, evaluasi, dan cache hasil pelatihan.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "heart.csv"
RANDOM_STATE = 42

# Daftar penyusun (nama, NIM). Dipakai di sidebar dan halaman Beranda.
PENYUSUN = [
    ("Yogi Firman Firdaus", "241011400458"),
    ("Dhasya Adrian Maulana", "241011400462"),
    ("Muhammad Furqan", "241011402893"),
]

WARNA_SEHAT = "#2a9d8f"
WARNA_SAKIT = "#e63946"
WARNA_AKSEN = "#d6336c"
WARNA_NETRAL = "#6c757d"

FITUR_NUMERIK = ["age", "trestbps", "chol", "thalach", "oldpeak"]
FITUR_KATEGORIK = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
# urutan kolom sama dengan dataset (dan notebook)
SEMUA_FITUR = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
               "oldpeak", "slope", "ca", "thal"]
N_FITUR = len(SEMUA_FITUR)

KETERANGAN = {
    "age": "Usia pasien (tahun)",
    "sex": "Jenis kelamin (1 = laki-laki, 0 = perempuan)",
    "cp": "Tipe nyeri dada (1 = angina tipikal, 2 = angina atipikal, 3 = nyeri non-angina, 4 = tanpa gejala)",
    "trestbps": "Tekanan darah saat istirahat (mm Hg)",
    "chol": "Kolesterol serum (mg/dl)",
    "fbs": "Gula darah puasa > 120 mg/dl (1 = ya, 0 = tidak)",
    "restecg": "Hasil EKG saat istirahat (0 = normal, 1 = kelainan gelombang ST-T, 2 = hipertrofi ventrikel kiri)",
    "thalach": "Detak jantung maksimum yang dicapai",
    "exang": "Angina akibat olahraga (1 = ya, 0 = tidak)",
    "oldpeak": "ST depression akibat olahraga relatif terhadap istirahat",
    "slope": "Kemiringan segmen ST saat puncak olahraga (1 = naik, 2 = datar, 3 = turun)",
    "ca": "Jumlah pembuluh darah utama yang terlihat pada fluoroskopi (0-3)",
    "thal": "Thalassemia (3 = normal, 6 = cacat tetap, 7 = cacat reversibel)",
}

# Label tampilan untuk fitur kategorik (dipakai di halaman prediksi)
LABEL_KATEGORI = {
    "sex": {0: "Perempuan", 1: "Laki-laki"},
    "cp": {1: "1 - Angina tipikal", 2: "2 - Angina atipikal", 3: "3 - Nyeri non-angina", 4: "4 - Tanpa gejala"},
    "fbs": {0: "0 - Tidak (<= 120)", 1: "1 - Ya (> 120)"},
    "restecg": {0: "0 - Normal", 1: "1 - Kelainan ST-T", 2: "2 - Hipertrofi ventrikel kiri"},
    "exang": {0: "0 - Tidak", 1: "1 - Ya"},
    "slope": {1: "1 - Naik", 2: "2 - Datar", 3: "3 - Turun"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "3 - Normal", 6: "6 - Cacat tetap", 7: "7 - Cacat reversibel"},
}


# --------------------------------------------------------------------------- #
# Tema
# --------------------------------------------------------------------------- #
def pasang_tema():
    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}
        h1 {{ letter-spacing: -0.5px; }}
        [data-testid="stMetric"] {{
            background: rgba(128,128,128,0.08);
            border: 1px solid rgba(128,128,128,0.20);
            border-left: 5px solid {WARNA_AKSEN};
            padding: 0.8rem 1rem; border-radius: 10px;
        }}
        .kotak {{
            border-radius: 10px; padding: 0.9rem 1.1rem; margin: 0.5rem 0 1rem 0;
            border: 1px solid rgba(128,128,128,0.25); background: rgba(128,128,128,0.07);
        }}
        .kotak.sebelum {{ border-left: 5px solid {WARNA_SAKIT}; }}
        .kotak.sesudah {{ border-left: 5px solid {WARNA_SEHAT}; }}
        .kotak.info    {{ border-left: 5px solid {WARNA_AKSEN}; }}
        .kotak b.tag   {{ font-size: 0.75rem; letter-spacing: 1px; }}
        .hero {{
            padding: 2rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
            background: linear-gradient(135deg, {WARNA_SAKIT} 0%, #7b2cbf 100%); color: white;
        }}
        .hero h1 {{ color: white; margin: 0 0 .3rem 0; }}
        .hero p  {{ color: rgba(255,255,255,.92); margin: 0; font-size: 1.05rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(judul, subjudul):
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{subjudul}</p></div>', unsafe_allow_html=True)


def kotak(isi, jenis="info", tag=None):
    label = f'<b class="tag">{tag}</b><br>' if tag else ""
    st.markdown(f'<div class="kotak {jenis}">{label}{isi}</div>', unsafe_allow_html=True)


def tata_letak_plotly(fig, tinggi=380):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def fmt(x, d=4):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:.{d}f}".replace(".", ",")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data
def muat_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    # Toleransi bila CSV versi lain memakai nama kolom 'num' (0-4)
    if "target" not in df.columns and "num" in df.columns:
        df["target"] = (df["num"] > 0).astype(int)
        df = df.drop(columns="num")
    return df


@st.cache_data
def siapkan_xy():
    df = muat_data()
    y = df["target"].astype(int)                  # 1 = sakit jantung = kelas positif
    X = df[SEMUA_FITUR]
    return X, y


@st.cache_data
def bagi_data():
    """Split 80/20 stratified dilakukan PERTAMA (mencegah data leakage)."""
    X, y = siapkan_xy()
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def daftar_fitur():
    return list(SEMUA_FITUR)


# --------------------------------------------------------------------------- #
# Preprocessing (mengikuti notebook: semua dipelajari dari data latih saja)
# --------------------------------------------------------------------------- #
NAMA_ALGO = ["SGD", "L-BFGS"]
WARNA_ALGO = {"SGD": "#9aa0a6", "L-BFGS": "#1a73e8"}


def _imputer(mar):
    return KNNImputer(n_neighbors=5) if mar else SimpleImputer(strategy="median")


def _ct(skew_cols):
    transformers = [("std", StandardScaler(), [c for c in SEMUA_FITUR if c not in skew_cols])]
    if skew_cols:
        transformers.append(("yj", PowerTransformer(method="yeo-johnson"), skew_cols))
    return ColumnTransformer(transformers)


@st.cache_resource(show_spinner="Menyiapkan preprocessing...")
def siapkan_preprocessing():
    """Imputasi -> (Yeo-Johnson untuk fitur menceng + StandardScaler) -> PCA >= 90% varians."""
    Xtr, Xte, ytr, yte = bagi_data()
    skew = Xtr[FITUR_NUMERIK].skew().round(2)
    skew_cols = skew[skew.abs() > 1].index.tolist()

    # Masalah 3: apakah missing bersifat acak? korelasi indikator-kosong dengan fitur lain
    miss_cols = Xtr.columns[Xtr.isna().any()].tolist()
    lengkap = Xtr.drop(columns=miss_cols)
    maks = {}
    for c in miss_cols:
        kor = lengkap.corrwith(Xtr[c].isna().astype(int)).abs()
        maks[c] = (float(kor.max()), str(kor.idxmax()))
    mar = any(v[0] > 0.3 for v in maks.values())

    imputer = _imputer(mar).fit(Xtr)
    Xtr_imp = pd.DataFrame(imputer.transform(Xtr), columns=Xtr.columns)
    Xte_imp = pd.DataFrame(imputer.transform(Xte), columns=Xtr.columns)
    ct = _ct(skew_cols).fit(Xtr_imp)
    kolom_sc = [c for c in SEMUA_FITUR if c not in skew_cols] + skew_cols
    Xtr_sc, Xte_sc = ct.transform(Xtr_imp), ct.transform(Xte_imp)

    var_kum = np.cumsum(PCA().fit(Xtr_sc).explained_variance_ratio_)
    n_pca = int(np.argmax(var_kum >= 0.90) + 1)
    pca = PCA(n_components=n_pca).fit(Xtr_sc)
    return dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, skew=skew, skew_cols=skew_cols,
                miss_cols=miss_cols, maks=maks, mar=mar, imputer=imputer, ct=ct,
                Xtr_imp=Xtr_imp, Xte_imp=Xte_imp, kolom_sc=kolom_sc,
                Xtr_sc=Xtr_sc, Xte_sc=Xte_sc, var_kum=var_kum, n_pca=n_pca, pca=pca,
                Xtr_pca=pca.transform(Xtr_sc), Xte_pca=pca.transform(Xte_sc))


def vif_notebook(D):
    """VIF = 1 / (1 - R^2) tiap fitur terhadap fitur lain (regresi linear)."""
    vif = {}
    for c in D.columns:
        lain = D.drop(columns=c)
        r2 = LinearRegression().fit(lain, D[c]).score(lain, D[c])
        vif[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(vif).sort_values()


# --------------------------------------------------------------------------- #
# Model: Regresi Logistik, L-BFGS (terpilih) vs SGD (pembanding)
# --------------------------------------------------------------------------- #
def buat_model(algo):
    if algo == "SGD":
        return SGDClassifier(loss="log_loss", max_iter=1000, random_state=RANDOM_STATE)
    return LogisticRegression(solver="lbfgs", max_iter=1000)


KONFIGURASI = pd.DataFrame(
    [
        ("L-BFGS (terpilih)", "LogisticRegression", "solver = lbfgs, max_iter = 1000", "Quasi-Newton, deterministik"),
        ("SGD (pembanding)", "SGDClassifier", "loss = log_loss, max_iter = 1000, random_state = 42", "Gradien stokastik, acak"),
    ],
    columns=["Algoritma optimasi", "Kelas scikit-learn", "Konfigurasi", "Sifat"],
)


def skor_model(m, X):
    return m.predict_proba(X)[:, 1]


def hitung_metrik(y_true, y_pred, prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    h = {
        "Akurasi": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    if prob is not None:
        h["ROC-AUC"] = roc_auc_score(y_true, prob)
        h["Log Loss"] = log_loss(y_true, prob)
    return h


@st.cache_resource(show_spinner="Melatih regresi logistik (L-BFGS dan SGD)...")
def jalankan_optimasi():
    """Dua algoritma optimasi pada dua set fitur: semua fitur dan hasil PCA."""
    P = siapkan_preprocessing()
    set_fitur = {"Semua fitur (13)": (P["Xtr_sc"], P["Xte_sc"]),
                 f"PCA ({P['n_pca']} komponen)": (P["Xtr_pca"], P["Xte_pca"])}
    baris, simpan, model = [], {}, {}
    for fitur, (Xa, Xb) in set_fitur.items():
        for algo in NAMA_ALGO:
            m = buat_model(algo).fit(Xa, P["ytr"])
            pred, prob = m.predict(Xb), skor_model(m, Xb)
            met = hitung_metrik(P["yte"], pred, prob)
            met["Iterasi"] = int(np.ravel(m.n_iter_)[0])
            baris.append({"Fitur": fitur, "Algoritma": algo, **met})
            simpan[(fitur, algo)] = (pred, prob)
            model[(fitur, algo)] = m
    return {"df": pd.DataFrame(baris), "simpan": simpan, "model": model,
            "fitur": list(set_fitur.keys())}


# --------------------------------------------------------------------------- #
# Model untuk halaman prediksi (menerima data mentah 13 fitur)
# --------------------------------------------------------------------------- #
def _pipeline_lengkap(algo, pakai_pca):
    P = siapkan_preprocessing()
    langkah = [("imputer", _imputer(P["mar"]).set_output(transform="pandas")),
               ("prep", _ct(P["skew_cols"]))]
    if pakai_pca:
        langkah.append(("pca", PCA(n_components=P["n_pca"])))
    langkah.append(("model", buat_model(algo)))
    return Pipeline(langkah)


@st.cache_resource(show_spinner="Menyiapkan model prediksi...")
def model_prediksi():
    P = siapkan_preprocessing()
    daftar = {}
    for algo, pca, nama in [("L-BFGS", False, "L-BFGS, semua fitur (terpilih)"),
                            ("L-BFGS", True, f"L-BFGS + PCA ({P['n_pca']} komponen)"),
                            ("SGD", False, "SGD, semua fitur"),
                            ("SGD", True, f"SGD + PCA ({P['n_pca']} komponen)")]:
        daftar[nama] = _pipeline_lengkap(algo, pca).fit(P["Xtr"], P["ytr"])
    return daftar


def ringkas_kualitas_data():
    """Pemeriksaan kualitas data mentah (dipakai halaman Beranda, Dataset & EDA)."""
    df = muat_data()
    X, y = siapkan_xy()
    q1, q3 = X[FITUR_NUMERIK].quantile(0.25), X[FITUR_NUMERIK].quantile(0.75)
    iqr = q3 - q1
    mask = (X[FITUR_NUMERIK] < q1 - 1.5 * iqr) | (X[FITUR_NUMERIK] > q3 + 1.5 * iqr)
    na = X.isna().sum()
    return {
        "baris": len(df), "kolom": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "missing_baris": int(X.isna().any(axis=1).sum()),
        "missing_per_kolom": na[na > 0].to_dict(),
        "duplikat": int(df.duplicated().sum()),
        "anomali": int((X[["age", "trestbps", "chol", "thalach"]] <= 0).any(axis=1).sum()),
        "outlier_baris": int(mask.any(axis=1).sum()), "outlier_sel": int(mask.sum().sum()),
        "miring": int((X[FITUR_NUMERIK].skew().abs() > 1).sum()),
        "sehat": int((y == 0).sum()), "sakit": int((y == 1).sum()),
        "rasio": (y == 0).sum() / (y == 1).sum(),
    }
