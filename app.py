"""
Dashboard Segmentasi Pelanggan (RFM + K-Means / Hierarchical / DBSCAN)
Dataset : Online Retail (UCI)
Jalankan: streamlit run app.py
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.metrics import pairwise_distances_argmin
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ------------------------------------------------------------------ KONFIGURASI
st.set_page_config(page_title="Segmentasi Pelanggan", page_icon="🛍️", layout="wide")

NAMA_FILE_DEFAULT = "Online Retail.xlsx"
FILE_PIPELINE = "pipeline_segmentasi.pkl"
RFM_COLS = ["Recency", "Frequency", "Monetary"]
K_BEST, LINK_BEST, EPS_BEST, MS_BEST = 4, "ward", 0.4, 10

WARNA = {
    "Pelanggan Utama": "#1D9E75",
    "Pelanggan Aktif": "#378ADD",
    "Pelanggan Mulai Pasif": "#EF9F27",
    "Pelanggan Hampir Hilang": "#E24B4A",
}
REKOMENDASI = {
    "Pelanggan Utama": "Pelanggan paling bernilai. Beri program loyalitas, akses awal produk baru, dan layanan prioritas.",
    "Pelanggan Aktif": "Aktif dan berpotensi naik kelas. Tawarkan cross-selling, bundling, dan insentif belanja berikutnya.",
    "Pelanggan Mulai Pasif": "Mulai jarang berbelanja. Kirim pengingat, rekomendasi personal, dan promo terbatas waktu.",
    "Pelanggan Hampir Hilang": "Hampir tidak aktif. Jalankan kampanye win-back dengan diskon khusus atau survei alasan berhenti.",
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 14px 16px;
                                 border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ DATA
@st.cache_data(show_spinner="Membaca data...")
def baca_data(sumber, nama):
    if nama.lower().endswith(".csv"):
        df = pd.read_csv(sumber, encoding="latin-1")
    else:
        df = pd.read_excel(sumber)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


@st.cache_data(show_spinner="Membersihkan data & menghitung RFM...")
def siapkan_rfm(df_mentah):
    df = df_mentah.copy()
    ringkas = {
        "baris_awal": len(df),
        "tanggal_awal": df["InvoiceDate"].min(),
        "tanggal_akhir": df["InvoiceDate"].max(),
        "tanpa_customer": int(df["CustomerID"].isnull().sum()),
        "duplikat": int(df.duplicated().sum()),
        "pembatalan": int(df["InvoiceNo"].astype(str).str.startswith("C").sum()),
        "tidak_valid": int(((df["Quantity"] <= 0) | (df["UnitPrice"] <= 0)).sum()),
    }
    df = df.dropna(subset=["CustomerID"]).drop_duplicates()
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["Total"] = df["Quantity"] * df["UnitPrice"]
    ringkas["baris_bersih"] = len(df)

    tgl_acuan = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (tgl_acuan - x.max()).days),
            Frequency=("InvoiceNo", "count"),
            Monetary=("Total", "sum"),
        )
        .reset_index()
    )
    ringkas["tgl_acuan"] = tgl_acuan
    return rfm, ringkas, df[["Country", "InvoiceDate", "Total"]]


@st.cache_data
def skala_data(rfm):
    X = rfm[RFM_COLS]
    X_scaled = StandardScaler().fit_transform(np.log1p(X))
    return X_scaled


@st.cache_resource(show_spinner="Menyiapkan model K-Means...")
def siapkan_pipeline(rfm):
    """Pakai pipeline .pkl dari Colab jika ada; jika tidak, latih ulang."""
    if os.path.exists(FILE_PIPELINE):
        pipe = joblib.load(FILE_PIPELINE)
    else:
        pipe = Pipeline([
            ("log", FunctionTransformer(np.log1p)),
            ("scaler", StandardScaler()),
            ("model", KMeans(n_clusters=K_BEST, n_init=10, random_state=42)),
        ])
        pipe.fit(rfm[RFM_COLS])
    return pipe


def beri_nama(profil):
    """Penamaan segmen otomatis dari profil RFM (tidak bergantung pada nomor cluster)."""
    if len(profil) != 4:
        return {c: f"Segmen {c}" for c in profil.index}
    skor = (profil["Monetary"].rank() + profil["Frequency"].rank()
            + (-profil["Recency"]).rank())
    nama = {skor.idxmax(): "Pelanggan Utama", skor.idxmin(): "Pelanggan Hampir Hilang"}
    sisa = profil.drop(index=list(nama.keys()))
    nama[sisa["Recency"].idxmin()] = "Pelanggan Aktif"
    nama[sisa["Recency"].idxmax()] = "Pelanggan Mulai Pasif"
    return nama


# ------------------------------------------------------------------ CROSS-VALIDATION
def label_validasi(algo, params, X_tr, X_va, seed=42):
    """Latih di data latih, lalu beri label pada data validasi (yang tidak ikut dilatih)."""
    if algo == 'K-Means':
        model = KMeans(n_clusters=params['k'], n_init=10, random_state=seed).fit(X_tr)
        return model.predict(X_va)
    if algo == 'Hierarchical':
        lab_tr = AgglomerativeClustering(n_clusters=params['k'],
                                         linkage=params['linkage']).fit_predict(X_tr)
        kelas = np.unique(lab_tr)
        pusat = np.array([X_tr[lab_tr == c].mean(axis=0) for c in kelas])
        return kelas[pairwise_distances_argmin(X_va, pusat)]
    # DBSCAN: titik validasi ikut cluster core point terdekat jika jaraknya <= eps, selain itu noise
    model = DBSCAN(eps=params['eps'], min_samples=params['min_samples']).fit(X_tr)
    if len(model.core_sample_indices_) == 0:
        return np.full(len(X_va), -1)
    core = X_tr[model.core_sample_indices_]
    lab_core = model.labels_[model.core_sample_indices_]
    jarak, idx = NearestNeighbors(n_neighbors=1).fit(core).kneighbors(X_va)
    return np.where(jarak[:, 0] <= params['eps'], lab_core[idx[:, 0]], -1)


def cv_clustering(X_log, algo, params, n_splits=5, seed=42):
    """K-fold CV untuk clustering. Scaler dilatih per fold agar tidak ada kebocoran data.
    Skor dihitung pada data validasi. Mengembalikan skor tiap fold."""
    hasil = []
    for tr, va in KFold(n_splits, shuffle=True, random_state=seed).split(X_log):
        sc = StandardScaler().fit(X_log[tr])
        X_tr, X_va = sc.transform(X_log[tr]), sc.transform(X_log[va])
        lab = label_validasi(algo, params, X_tr, X_va, seed)
        m = lab != -1
        if len(set(lab[m])) < 2:
            hasil.append([np.nan, np.nan, np.nan, 1 - m.mean()])
            continue
        hasil.append([silhouette_score(X_va[m], lab[m]),
                      davies_bouldin_score(X_va[m], lab[m]),
                      calinski_harabasz_score(X_va[m], lab[m]),
                      1 - m.mean()])
    return np.array(hasil)


def ringkas_cv(skor):
    return {'Silhouette_CV': np.nanmean(skor[:, 0]), 'Silhouette_std': np.nanstd(skor[:, 0]),
            'DB_CV': np.nanmean(skor[:, 1]), 'CH_CV': np.nanmean(skor[:, 2]),
            'Noise_%': np.mean(skor[:, 3]) * 100}


def tuning_cv(X_log, n_splits=5, progress=None):
    baris = []
    for k in range(2, 11):
        baris.append(['K-Means', f'k={k}', {'k': k}])
    for link in ['ward', 'complete', 'average']:
        for k in range(2, 11):
            baris.append(['Hierarchical', f'{link}, k={k}', {'k': k, 'linkage': link}])
    for eps in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
        for ms in [5, 10, 15, 20]:
            baris.append(['DBSCAN', f'eps={eps}, ms={ms}', {'eps': eps, 'min_samples': ms}])
    out = []
    for i, (algo, nama, params) in enumerate(baris):
        if progress is not None:
            progress((i + 1) / len(baris))
        out.append([algo, nama] + list(ringkas_cv(cv_clustering(X_log, algo, params, n_splits)).values()))
    return pd.DataFrame(out, columns=['Model', 'Parameter', 'Silhouette_CV', 'Silhouette_std',
                                      'DB_CV', 'CH_CV', 'Noise_%'])



# ------------------------------------------------------------------ SIDEBAR
st.sidebar.title("🛍️ Segmentasi Pelanggan")
st.sidebar.caption("RFM · K-Means · Hierarchical · DBSCAN")

menu = st.sidebar.radio(
    "Menu",
    ["📊 Ringkasan Data", "🧪 Evaluasi Model", "🎯 Profil Segmen", "🔮 Prediksi Pelanggan"],
)

st.sidebar.divider()
upload = st.sidebar.file_uploader("Upload Online Retail (.xlsx / .csv)", type=["xlsx", "csv"])

if upload is not None:
    df_mentah = baca_data(upload, upload.name)
elif os.path.exists(NAMA_FILE_DEFAULT):
    df_mentah = baca_data(NAMA_FILE_DEFAULT, NAMA_FILE_DEFAULT)
else:
    st.title("Segmentasi Pelanggan")
    st.info("Upload file **Online Retail.xlsx** di sidebar untuk memulai.")
    st.stop()

rfm, ringkas, df_bersih = siapkan_rfm(df_mentah)
X_scaled = skala_data(rfm)
X_log = np.log1p(rfm[RFM_COLS]).values
KUNCI_DATA = f"{len(rfm)}-{rfm['Monetary'].sum():.2f}"
pipe = siapkan_pipeline(rfm)
rfm = rfm.copy()
rfm["Cluster"] = pipe.predict(rfm[RFM_COLS])

profil = rfm.groupby("Cluster").agg(
    Jumlah=("CustomerID", "count"),
    Recency=("Recency", "mean"),
    Frequency=("Frequency", "mean"),
    Monetary=("Monetary", "mean"),
    Total_Monetary=("Monetary", "sum"),
)
profil["Persen_Pelanggan"] = profil["Jumlah"] / profil["Jumlah"].sum() * 100
profil["Kontribusi_Monetary"] = profil["Total_Monetary"] / profil["Total_Monetary"].sum() * 100
NAMA = beri_nama(profil)
rfm["Segmen"] = rfm["Cluster"].map(NAMA)
profil["Segmen"] = profil.index.map(NAMA)


# ------------------------------------------------------------------ 1. RINGKASAN DATA
if menu == "📊 Ringkasan Data":
    st.title("📊 Ringkasan Data")
    st.caption(f"Periode {ringkas['tanggal_awal']:%d %b %Y} – {ringkas['tanggal_akhir']:%d %b %Y}")

    c = st.columns(4)
    c[0].metric("Baris awal", f"{ringkas['baris_awal']:,}")
    c[1].metric("Baris setelah dibersihkan", f"{ringkas['baris_bersih']:,}")
    c[2].metric("Jumlah pelanggan", f"{len(rfm):,}")
    c[3].metric("Tanggal acuan", f"{ringkas['tgl_acuan']:%d %b %Y}")

    st.subheader("Kualitas data")
    kualitas = pd.DataFrame({
        "Masalah": ["Tanpa CustomerID", "Baris duplikat", "Transaksi pembatalan (awalan C)",
                    "Quantity / UnitPrice ≤ 0"],
        "Jumlah": [ringkas["tanpa_customer"], ringkas["duplikat"],
                   ringkas["pembatalan"], ringkas["tidak_valid"]],
    })
    kualitas["Persen"] = (kualitas["Jumlah"] / ringkas["baris_awal"] * 100).round(2)
    st.dataframe(kualitas, hide_index=True, use_container_width=True)

    st.subheader("Distribusi RFM")
    kolom = st.columns(3)
    for k, col in zip(RFM_COLS, kolom):
        fig = px.histogram(rfm, x=k, nbins=40, title=k)
        fig.update_layout(height=280, margin=dict(l=0, r=0, t=40, b=0), showlegend=False)
        col.plotly_chart(fig, use_container_width=True)

    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.subheader("Korelasi RFM")
        fig = px.imshow(rfm[RFM_COLS].corr().round(2), text_auto=True,
                        color_continuous_scale="Blues", zmin=-1, zmax=1)
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with kanan:
        st.subheader("Top 10 negara (jumlah transaksi)")
        negara = df_bersih["Country"].value_counts().head(10).reset_index()
        negara.columns = ["Negara", "Transaksi"]
        fig = px.bar(negara.sort_values("Transaksi"), x="Transaksi", y="Negara", orientation="h")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Lihat tabel RFM"):
        st.dataframe(rfm[["CustomerID"] + RFM_COLS].describe().round(2), use_container_width=True)
        st.dataframe(rfm[["CustomerID"] + RFM_COLS].head(100), use_container_width=True)


# ------------------------------------------------------------------ 2. EVALUASI MODEL
elif menu == "🧪 Evaluasi Model":
    st.title("🧪 Evaluasi & Tuning Model")
    tab1, tab2, tab3, tab_cv, tab4, tab5 = st.tabs(
        ["K-Means", "Hierarchical", "DBSCAN", "Tuning CV", "Perbandingan", "Uji Stabilitas"])

    # ---- K-Means
    with tab1:
        if st.button("Jalankan tuning K-Means (K = 2–10)"):
            hasil = []
            bar = st.progress(0.0)
            for i, k in enumerate(range(2, 11)):
                lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
                hasil.append([k, lab.inertia_,
                              silhouette_score(X_scaled, lab.labels_),
                              davies_bouldin_score(X_scaled, lab.labels_),
                              calinski_harabasz_score(X_scaled, lab.labels_)])
                bar.progress((i + 1) / 9)
            bar.empty()
            st.session_state["tab_km"] = pd.DataFrame(
                hasil, columns=["K", "WCSS", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz"])
        if "tab_km" in st.session_state:
            t = st.session_state["tab_km"]
            a, b = st.columns(2)
            a.plotly_chart(px.line(t, x="K", y="WCSS", markers=True, title="Elbow"),
                           use_container_width=True)
            b.plotly_chart(px.line(t, x="K", y="Silhouette", markers=True, title="Silhouette"),
                           use_container_width=True)
            st.dataframe(t.round(3), hide_index=True, use_container_width=True)
        else:
            st.info("Klik tombol di atas untuk menghitung Elbow & Silhouette.")

    # ---- Hierarchical
    with tab2:
        st.caption("Dendrogram memakai linkage Ward pada 30 cabang terakhir.")
        if st.button("Tampilkan dendrogram & tuning Hierarchical"):
            fig, ax = plt.subplots(figsize=(10, 3.5))
            dendrogram(linkage(X_scaled, method="ward"), truncate_mode="lastp", p=30, ax=ax)
            ax.set_title("Dendrogram (Ward)")
            st.pyplot(fig)
            hasil = []
            bar = st.progress(0.0)
            n = 0
            for link in ["ward", "complete", "average"]:
                for k in range(2, 11):
                    lab = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X_scaled)
                    hasil.append([link, k, silhouette_score(X_scaled, lab),
                                  davies_bouldin_score(X_scaled, lab),
                                  calinski_harabasz_score(X_scaled, lab)])
                    n += 1
                    bar.progress(n / 27)
            bar.empty()
            st.session_state["tab_h"] = pd.DataFrame(
                hasil, columns=["Linkage", "K", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz"])
        if "tab_h" in st.session_state:
            t = st.session_state["tab_h"]
            st.plotly_chart(px.line(t, x="K", y="Silhouette", color="Linkage", markers=True,
                                    title="Silhouette per linkage"), use_container_width=True)
            st.dataframe(t.sort_values("Silhouette", ascending=False).head(10).round(3),
                         hide_index=True, use_container_width=True)

    # ---- DBSCAN
    with tab3:
        if st.button("Jalankan tuning DBSCAN"):
            jarak, _ = NearestNeighbors(n_neighbors=5).fit(X_scaled).kneighbors(X_scaled)
            st.session_state["kdist"] = np.sort(jarak[:, -1])
            hasil = []
            for eps in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
                for ms in [5, 10, 15, 20]:
                    lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)
                    n_cl = len(set(lab)) - (1 if -1 in lab else 0)
                    sil = np.nan
                    if n_cl >= 2:
                        m = lab != -1
                        sil = silhouette_score(X_scaled[m], lab[m])
                    hasil.append([eps, ms, n_cl, int((lab == -1).sum()), sil])
            st.session_state["tab_d"] = pd.DataFrame(
                hasil, columns=["eps", "min_samples", "n_cluster", "noise", "Silhouette"])
        if "tab_d" in st.session_state:
            st.plotly_chart(px.line(y=st.session_state["kdist"], title="k-distance (k=5)",
                                    labels={"y": "Jarak", "index": "Titik (terurut)"}),
                            use_container_width=True)
            st.dataframe(st.session_state["tab_d"].sort_values("Silhouette", ascending=False)
                         .head(10).round(3), hide_index=True, use_container_width=True)

    # ---- Tuning dengan cross-validation
    with tab_cv:
        st.markdown(
            "**K-fold cross-validation untuk clustering.** Tiap fold: scaler dan model dilatih pada "
            "data latih, lalu skor Silhouette, Davies-Bouldin, dan Calinski-Harabasz dihitung pada "
            "data validasi yang tidak ikut dilatih. Skor akhir adalah rata-rata seluruh fold."
        )
        n_fold = st.slider("Jumlah fold", 3, 10, 5)
        if st.button("Jalankan tuning CV (semua model)", type="primary"):
            bar = st.progress(0.0)
            st.session_state["tab_cv"] = (KUNCI_DATA, n_fold,
                                          tuning_cv(X_log, n_fold, progress=bar.progress))
            bar.empty()
        hasil_cv = st.session_state.get("tab_cv")
        if hasil_cv is not None and hasil_cv[0] == KUNCI_DATA:
            _, n_dipakai, t = hasil_cv
            st.caption(f"Hasil dengan {n_dipakai}-fold CV.")
            batas_noise = st.slider("Batas maksimum noise DBSCAN (%)", 0, 50, 20,
                                    help="Kombinasi dengan noise di atas batas tidak diperingkat, "
                                         "karena Silhouette bisa tinggi hanya dari sedikit titik tersisa.")
            t = t[t["Noise_%"] <= batas_noise]
            terbaik = (t.sort_values("Silhouette_CV", ascending=False)
                       .groupby("Model").head(1).reset_index(drop=True))
            st.subheader("Parameter terbaik tiap model")
            st.dataframe(terbaik.round(3), hide_index=True, use_container_width=True)
            fig = px.bar(terbaik, x="Model", y="Silhouette_CV", error_y="Silhouette_std",
                         text="Parameter", title="Silhouette CV (rata-rata ± simpangan baku antar fold)")
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("10 kombinasi teratas")
            st.dataframe(t.sort_values("Silhouette_CV", ascending=False).head(10).round(3),
                         hide_index=True, use_container_width=True)
            st.download_button("Unduh seluruh hasil CV (CSV)", t.to_csv(index=False).encode(),
                               "hasil_tuning_cv.csv", "text/csv")
        elif hasil_cv is not None:
            st.warning("Data berubah sejak tuning terakhir. Jalankan ulang tuning CV.")

    # ---- Perbandingan
    with tab4:
        a, b, c = st.columns(3)
        k_best = a.number_input("K (K-Means & Hierarchical)", 2, 10, K_BEST)
        eps = b.number_input("eps (DBSCAN)", 0.1, 2.0, EPS_BEST, 0.1)
        ms = c.number_input("min_samples (DBSCAN)", 2, 50, MS_BEST)

        lab_km = KMeans(n_clusters=k_best, n_init=10, random_state=42).fit_predict(X_scaled)
        lab_ag = AgglomerativeClustering(n_clusters=k_best, linkage=LINK_BEST).fit_predict(X_scaled)
        lab_db = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)

        def nilai(lab):
            m = lab != -1
            if len(set(lab[m])) < 2:
                return [np.nan] * 3
            return [silhouette_score(X_scaled[m], lab[m]),
                    davies_bouldin_score(X_scaled[m], lab[m]),
                    calinski_harabasz_score(X_scaled[m], lab[m])]

        tab = pd.DataFrame([nilai(lab_km), nilai(lab_ag), nilai(lab_db)],
                           index=["K-Means", "Hierarchical", "DBSCAN"],
                           columns=["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"])
        st.dataframe(tab.round(3), use_container_width=True)
        st.caption(f"Noise point DBSCAN: **{(lab_db == -1).sum():,}** pelanggan. "
                   "Silhouette ↑ dan Calinski-Harabasz ↑ lebih baik; Davies-Bouldin ↓ lebih baik.")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, lab, judul in zip(axes, [lab_km, lab_ag, lab_db],
                                  ["K-Means", "Hierarchical", "DBSCAN"]):
            ax.scatter(X_scaled[:, 1], X_scaled[:, 2], c=lab, cmap="tab10", s=12)
            ax.set_title(judul)
            ax.set_xlabel("Frequency (log, scaled)")
            ax.set_ylabel("Monetary (log, scaled)")
        st.pyplot(fig)

    # ---- Stabilitas
    with tab5:
        st.caption("Subsampling 80% data × 5 ulangan, diukur dengan Adjusted Rand Index (ARI).")
        if st.button("Hitung ARI"):
            lab_full = KMeans(n_clusters=K_BEST, n_init=10, random_state=42).fit_predict(X_scaled)
            ari = []
            for seed in range(5):
                idx = np.random.default_rng(seed).choice(len(X_scaled), int(0.8 * len(X_scaled)),
                                                         replace=False)
                lab_sub = KMeans(n_clusters=K_BEST, n_init=10, random_state=seed).fit_predict(X_scaled[idx])
                ari.append(adjusted_rand_score(lab_full[idx], lab_sub))
            st.metric("ARI rata-rata", f"{np.mean(ari):.3f}")
            st.plotly_chart(px.bar(x=[f"Ulangan {i+1}" for i in range(5)], y=ari,
                                   labels={"x": "", "y": "ARI"}), use_container_width=True)


# ------------------------------------------------------------------ 3. PROFIL SEGMEN
elif menu == "🎯 Profil Segmen":
    st.title("🎯 Profil Segmen (K-Means)")

    urut = ["Pelanggan Utama", "Pelanggan Aktif", "Pelanggan Mulai Pasif", "Pelanggan Hampir Hilang"]
    p = profil.reset_index().set_index("Segmen")
    urut = [u for u in urut if u in p.index] or list(p.index)

    cols = st.columns(len(urut))
    for col, nm in zip(cols, urut):
        col.metric(nm, f"{int(p.loc[nm, 'Jumlah']):,}",
                   f"{p.loc[nm, 'Persen_Pelanggan']:.1f}% pelanggan", delta_color="off")

    a, b = st.columns(2)
    with a:
        fig = px.pie(p.reset_index(), names="Segmen", values="Jumlah", hole=.5,
                     color="Segmen", color_discrete_map=WARNA, title="Proporsi pelanggan")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.pie(p.reset_index(), names="Segmen", values="Total_Monetary", hole=.5,
                     color="Segmen", color_discrete_map=WARNA, title="Kontribusi pendapatan")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Profil relatif terhadap rata-rata seluruh pelanggan")
    rata = rfm[RFM_COLS].mean()
    rasio = (p[RFM_COLS] / rata).loc[urut]
    fig = go.Figure()
    for k in RFM_COLS:
        fig.add_bar(name=k, x=urut, y=rasio[k])
    fig.add_hline(y=1, line_dash="dash", line_color="gray")
    fig.update_layout(barmode="group", height=360, yaxis_title="Rasio terhadap rata-rata",
                      margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sebaran pelanggan")
    sampel = rfm.sample(min(3000, len(rfm)), random_state=1)
    fig = px.scatter(sampel, x="Frequency", y="Monetary", color="Segmen", log_x=True, log_y=True,
                     color_discrete_map=WARNA, hover_data=["CustomerID", "Recency"], opacity=.7)
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tabel profil & rekomendasi")
    tabel = p.loc[urut, ["Jumlah", "Persen_Pelanggan", "Recency", "Frequency", "Monetary",
                         "Kontribusi_Monetary"]].round(1)
    tabel["Rekomendasi"] = [REKOMENDASI.get(u, "-") for u in urut]
    st.dataframe(tabel, use_container_width=True)

    pilih = st.selectbox("Lihat daftar pelanggan pada segmen", urut)
    hasil = rfm[rfm["Segmen"] == pilih][["CustomerID"] + RFM_COLS].sort_values("Monetary", ascending=False)
    st.dataframe(hasil, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Unduh seluruh hasil segmentasi (CSV)",
                       rfm[["CustomerID"] + RFM_COLS + ["Cluster", "Segmen"]].to_csv(index=False).encode(),
                       "hasil_segmentasi.csv", "text/csv")


# ------------------------------------------------------------------ 4. PREDIKSI
else:
    st.title("🔮 Prediksi Segmen Pelanggan")
    tab_a, tab_b = st.tabs(["Satu pelanggan", "Banyak pelanggan (CSV)"])

    with tab_a:
        c1, c2, c3 = st.columns(3)
        r = c1.number_input("Recency (hari sejak transaksi terakhir)", 0, 1000, 30)
        f = c2.number_input("Frequency (jumlah transaksi)", 1, 10000, 5)
        m = c3.number_input("Monetary (total belanja)", 0.0, 1_000_000.0, 1200.0, 100.0)

        if st.button("Prediksi segmen", type="primary"):
            x_baru = pd.DataFrame([[r, f, m]], columns=RFM_COLS)
            cl = int(pipe.predict(x_baru)[0])
            nm = NAMA.get(cl, f"Segmen {cl}")
            st.markdown(
                f"<div style='padding:16px 20px;border-radius:12px;"
                f"background:{WARNA.get(nm, '#888')}22;border-left:6px solid {WARNA.get(nm, '#888')}'>"
                f"<div style='font-size:13px;opacity:.7'>Segmen pelanggan</div>"
                f"<div style='font-size:26px;font-weight:600'>{nm}</div>"
                f"<div style='margin-top:6px'>{REKOMENDASI.get(nm, '')}</div></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            pr = profil.loc[cl, RFM_COLS]
            fig = go.Figure()
            fig.add_bar(name="Pelanggan ini", x=RFM_COLS, y=[r, f, m])
            fig.add_bar(name=f"Rata-rata {nm}", x=RFM_COLS, y=pr.values)
            fig.update_layout(barmode="group", height=320, yaxis_type="log",
                              margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)

    with tab_b:
        st.caption("CSV wajib punya kolom: Recency, Frequency, Monetary")
        file = st.file_uploader("Upload CSV", type=["csv"], key="batch")
        if file is not None:
            data = pd.read_csv(file)
            if not set(RFM_COLS).issubset(data.columns):
                st.error("Kolom Recency, Frequency, dan Monetary belum lengkap.")
            else:
                data["Cluster"] = pipe.predict(data[RFM_COLS])
                data["Segmen"] = data["Cluster"].map(NAMA)
                st.dataframe(data, use_container_width=True)
                st.download_button("⬇️ Unduh hasil", data.to_csv(index=False).encode(),
                                   "prediksi_segmen.csv", "text/csv")