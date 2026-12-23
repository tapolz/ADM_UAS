"""Dashboard Streamlit: klasterisasi kemiskinan 38 provinsi (PCA + 4 metode).

Jalankan:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import linkage
from scipy.stats import chi2, f_oneway
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statsmodels.multivariate.manova import MANOVA

FITUR = ["Persen_Miskin", "TPT", "P1_Kedalaman", "P2_Keparahan", "PDRB_Perkapita"]
KOLOM_PCA = ["PC1", "PC2"]
METODE = {"K-Means": "KMeans", "Hierarchical": "Hierarchical", "GMM": "GMM", "DBSCAN": "DBSCAN"}
K_RANGE = list(range(2, 9))
SEED = 42
N_INIT = 10
ALPHA = 0.05
WARNA_SEBELUM, WARNA_SESUDAH = "#4C72B0", "#55A868"
PALET = px.colors.qualitative.D3
DATA_PATH = Path(__file__).parent / "dataset" / "data_kemiskinan_tpt_provinsi.csv"

st.set_page_config(page_title="Klasterisasi Kemiskinan Provinsi", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- data & model
@st.cache_data
def muat_data(sumber):
    df = pd.read_csv(sumber)
    kurang = {"Provinsi", "Tahun", *FITUR} - set(df.columns)
    if kurang:
        raise ValueError(f"Kolom tidak ditemukan: {', '.join(sorted(kurang))}")
    df["Provinsi"] = df["Provinsi"].astype(str).str.strip()
    return df


@st.cache_data
def siapkan(df_raw):
    """Imputasi median, rata-rata per provinsi, log1p PDRB, lalu standardisasi."""
    df = df_raw.copy()
    df[FITUR] = df[FITUR].fillna(df[FITUR].median())
    prov = df.groupby("Provinsi", as_index=False)[FITUR].mean()
    trans = prov.copy()
    trans["PDRB_Perkapita"] = np.log1p(trans["PDRB_Perkapita"])
    scaled = pd.DataFrame(StandardScaler().fit_transform(trans[FITUR]), columns=FITUR)
    scaled.insert(0, "Provinsi", prov["Provinsi"])
    return prov, trans, scaled


def kmo_bartlett(x):
    """KMO (per variabel & keseluruhan) dan uji Bartlett, dihitung langsung dari matriks korelasi."""
    n, p = x.shape
    r = np.corrcoef(x, rowvar=False)
    inv = np.linalg.pinv(r)
    d = np.sqrt(np.diag(inv))
    parsial = -inv / np.outer(d, d)
    r2, q2 = r ** 2, parsial ** 2
    np.fill_diagonal(r2, 0)
    np.fill_diagonal(q2, 0)
    msa = r2.sum(0) / (r2.sum(0) + q2.sum(0))
    kmo = r2.sum() / (r2.sum() + q2.sum())
    chi = -(n - 1 - (2 * p + 5) / 6) * np.linalg.slogdet(r)[1]
    return msa, kmo, chi, chi2.sf(chi, p * (p - 1) / 2)


@st.cache_data
def jalankan_pca(scaled):
    x = scaled[FITUR].to_numpy()
    penuh = PCA().fit(x)
    pca = PCA(n_components=2)
    skor = pd.DataFrame(pca.fit_transform(x), columns=KOLOM_PCA)
    skor.insert(0, "Provinsi", scaled["Provinsi"])
    loading = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_),
                           index=FITUR, columns=KOLOM_PCA)
    return penuh.explained_variance_, penuh.explained_variance_ratio_, skor, loading


@st.cache_data
def evaluasi_k(x):
    baris = []
    for k in K_RANGE:
        km = KMeans(k, random_state=SEED, n_init=N_INIT).fit(x)
        gmm = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=N_INIT)
        lab_gmm = gmm.fit_predict(x)
        baris.append({"k": k, "Inertia": km.inertia_,
                      "Sil. K-Means": silhouette_score(x, km.labels_),
                      "AIC": gmm.aic(x), "BIC": gmm.bic(x),
                      "Sil. GMM": silhouette_score(x, lab_gmm)})
    return pd.DataFrame(baris)


@st.cache_data
def sil_hierarchical(x, metode_linkage):
    return [silhouette_score(x, AgglomerativeClustering(k, linkage=metode_linkage).fit_predict(x))
            for k in K_RANGE]


@st.cache_data
def klasterisasi(x, k_km, k_hier, metode_linkage, k_gmm, eps, min_samples):
    km = KMeans(k_km, random_state=SEED, n_init=N_INIT).fit(x)
    gmm = GaussianMixture(k_gmm, covariance_type="full", random_state=SEED, n_init=N_INIT).fit(x)
    label = {
        "KMeans": km.labels_,
        "Hierarchical": AgglomerativeClustering(k_hier, linkage=metode_linkage).fit_predict(x),
        "GMM": gmm.predict(x),
        "DBSCAN": DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x),
    }
    return pd.DataFrame(label), km.cluster_centers_, gmm.predict_proba(x).max(axis=1)


def skor_klaster(x, label):
    """Metrik internal; noise DBSCAN (-1) tidak diikutkan."""
    mask = label != -1
    n_klaster = len(set(label[mask]))
    valid = 2 <= n_klaster < mask.sum()
    hitung = lambda f: f(x[mask], label[mask]) if valid else np.nan
    return {"Jumlah_Klaster": n_klaster, "Noise": int((~mask).sum()),
            "Silhouette (↑)": hitung(silhouette_score),
            "DBI (↓)": hitung(davies_bouldin_score),
            "CHI (↑)": hitung(calinski_harabasz_score)}


def nama_klaster(k):
    return "Noise" if k == -1 else f"Klaster {k}"


# ---------------------------------------------------------------- grafik
def peta_klaster(data, kolom=None, centroids=None, judul="", label_teks=True, tinggi=560):
    d = data.copy()
    teks = "Provinsi" if label_teks else None
    if kolom is None:
        fig = px.scatter(d, x="PC1", y="PC2", text=teks, hover_name="Provinsi",
                         color_discrete_sequence=[WARNA_SEBELUM])
    else:
        d["Klaster"] = d[kolom].map(nama_klaster)
        urutan = [nama_klaster(k) for k in sorted(d[kolom].unique())]
        warna = {nama_klaster(k): "#222222" if k == -1 else PALET[k % len(PALET)]
                 for k in d[kolom].unique()}
        fig = px.scatter(d, x="PC1", y="PC2", color="Klaster", text=teks, hover_name="Provinsi",
                         category_orders={"Klaster": urutan}, color_discrete_map=warna)
        fig.update_traces(marker_symbol="x", selector={"name": "Noise"})
    fig.update_traces(marker_size=10, textposition="top center", textfont_size=9)
    if centroids is not None:
        fig.add_scatter(x=centroids[:, 0], y=centroids[:, 1], mode="markers", name="Centroid",
                        marker={"symbol": "diamond", "size": 16, "color": "#888888"})
    fig.update_layout(title=judul, height=tinggi)
    return fig


def garis(x, y, judul, sumbu_x, sumbu_y, warna=WARNA_SEBELUM):
    fig = px.line(x=x, y=y, markers=True, title=judul, labels={"x": sumbu_x, "y": sumbu_y})
    fig.update_traces(line_color=warna)
    return fig


def heatmap(matriks, judul, skala="RdBu_r", zmin=-1, zmax=1):
    fig = px.imshow(matriks, text_auto=".2f", color_continuous_scale=skala,
                    zmin=zmin, zmax=zmax, aspect="auto", title=judul)
    return fig


def tampil(fig):
    st.plotly_chart(fig, width="stretch")


def tabel(df, **kw):
    st.dataframe(df, width="stretch", **kw)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📊 Menu")
halaman = st.sidebar.radio("Halaman", [
    "Ringkasan", "Data & Outlier", "Preprocessing", "PCA",
    "Klasterisasi", "Perbandingan Metode", "Profil & Uji Statistik"])

unggahan = st.sidebar.file_uploader("Ganti dataset (CSV, opsional)", type="csv")

with st.sidebar.expander("⚙️ Parameter model"):
    k_km = st.slider("K-Means: jumlah klaster", 2, 8, 2)
    k_hier = st.slider("Hierarchical: jumlah klaster", 2, 8, 2)
    metode_linkage = st.selectbox("Linkage", ["ward", "complete", "average"])
    k_gmm = st.slider("GMM: jumlah komponen", 2, 8, 3)
    eps = st.slider("DBSCAN: eps", 0.3, 2.0, 1.1, 0.1)
    min_samples = st.slider("DBSCAN: min_samples", 2, 10, 4)

try:
    df_raw = muat_data(unggahan if unggahan is not None else DATA_PATH)
except FileNotFoundError:
    st.error("Dataset tidak ditemukan. Taruh di `dataset/data_kemiskinan_tpt_provinsi.csv` "
             "atau unggah lewat sidebar.")
    st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()

df_prov, df_transform, df_scaled = siapkan(df_raw)
eigen, rasio, df_pca, loading = jalankan_pca(df_scaled)
X = df_pca[KOLOM_PCA].to_numpy()
label, centroids, prob_gmm = klasterisasi(X, k_km, k_hier, metode_linkage, k_gmm, eps, min_samples)
df_hasil = pd.concat([df_pca, label], axis=1)
df_eval = pd.DataFrame([{"Metode": n, **skor_klaster(X, label[c].to_numpy())}
                        for n, c in METODE.items()])

st.title("Klasterisasi Kemiskinan Provinsi di Indonesia")
st.caption("PCA dan empat metode klasterisasi, data rata-rata per provinsi "
           f"tahun {', '.join(map(str, sorted(df_raw['Tahun'].unique())))}")

# ---------------------------------------------------------------- halaman
if halaman == "Ringkasan":
    a, b, c, d = st.columns(4)
    a.metric("Jumlah provinsi", len(df_prov))
    b.metric("Varians PC1 + PC2", f"{rasio[:2].sum():.2%}")
    c.metric("Silhouette K-Means", f"{df_eval.iloc[0]['Silhouette (↑)']:.3f}")
    d.metric("Jumlah klaster K-Means", k_km)

    tampil(peta_klaster(df_hasil, "KMeans", centroids, f"K-Means (k = {k_km})"))

    st.subheader("Kesimpulan")
    rata = df_prov[FITUR].groupby(label["KMeans"]).mean()
    for k in rata["Persen_Miskin"].sort_values().index:
        anggota = df_prov.loc[label["KMeans"] == k, "Provinsi"]
        r = rata.loc[k]
        st.markdown(
            f"**Klaster {k} ({len(anggota)} provinsi)** memiliki rata-rata penduduk miskin "
            f"{r['Persen_Miskin']:.2f}%, kedalaman kemiskinan (P1) {r['P1_Kedalaman']:.2f}, "
            f"keparahan (P2) {r['P2_Keparahan']:.2f}, dan TPT {r['TPT']:.2f}%. "
            f"Anggotanya adalah {', '.join(anggota)}.")
    tertinggi = rata["Persen_Miskin"].idxmax()
    st.info(f"Klaster {tertinggi} punya tingkat kemiskinan rata-rata tertinggi sehingga layak "
            "diprioritaskan dalam penanggulangan kemiskinan.")
    st.caption("Keterbatasan: jumlah observasi kecil, data hanya rata-rata dua tahun, dan nilai "
               "ekstrem provinsi di Papua dapat memengaruhi hasil.")

elif halaman == "Data & Outlier":
    a, b, c = st.columns(3)
    a.metric("Baris data mentah", len(df_raw))
    b.metric("Provinsi unik", df_raw["Provinsi"].nunique())
    c.metric("Missing value", int(df_raw[FITUR].isna().sum().sum()))
    t1, t2, t3 = st.tabs(["Data", "Outlier IQR", "Outlier Z-Score"])
    with t1:
        st.markdown("**Data mentah**")
        tabel(df_raw, hide_index=True)
        st.markdown("**Rata-rata per provinsi**")
        tabel(df_prov.round(2), hide_index=True)
        st.download_button("Unduh data agregasi (CSV)", df_prov.to_csv(index=False),
                           "data_agregasi_provinsi.csv", "text/csv")
    with t2:
        fig = make_subplots(1, len(FITUR), subplot_titles=FITUR)
        for i, col in enumerate(FITUR, 1):
            fig.add_box(y=df_prov[col], text=df_prov["Provinsi"], name="", showlegend=False,
                        marker_color=WARNA_SEBELUM, row=1, col=i)
        fig.update_layout(height=420)
        tampil(fig)
        baris = []
        for col in FITUR:
            q1, q3 = df_prov[col].quantile([0.25, 0.75])
            bawah, atas = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            for _, r in df_prov[(df_prov[col] < bawah) | (df_prov[col] > atas)].iterrows():
                baris.append({"Variabel": col, "Provinsi": r["Provinsi"], "Nilai": round(r[col], 2),
                              "Batas bawah": round(bawah, 2), "Batas atas": round(atas, 2)})
        tabel(pd.DataFrame(baris), hide_index=True)
    with t3:
        ambang = st.slider("Ambang |Z|", 1.5, 4.0, 2.5, 0.1)
        z = (df_prov[FITUR] - df_prov[FITUR].mean()) / df_prov[FITUR].std()
        baris = [{"Variabel": col, "Provinsi": df_prov.at[i, "Provinsi"],
                  "Nilai": round(df_prov.at[i, col], 2), "Z_Score": round(z.at[i, col], 2)}
                 for col in FITUR for i in z.index[z[col].abs() > ambang]]
        if baris:
            tabel(pd.DataFrame(baris), hide_index=True)
        else:
            st.success("Tidak ada outlier pada ambang ini.")

elif halaman == "Preprocessing":
    awal = df_prov["PDRB_Perkapita"].skew()
    akhir = df_transform["PDRB_Perkapita"].skew()
    st.markdown(
        f"PDRB per kapita sangat miring ke kanan, jadi diterapkan transformasi **log1p** "
        f"(skewness {awal:.2f} menjadi {akhir:.2f}), lalu semua variabel distandardisasi. "
        "Outlier kemiskinan di wilayah Papua sengaja dipertahankan karena diasumsikan "
        "mencerminkan kondisi nyata.")
    var = st.selectbox("Variabel", FITUR, index=4)
    a, b = st.columns(2)
    for kolom, data, judul, warna in [(a, df_prov, "Sebelum", WARNA_SEBELUM),
                                      (b, df_scaled, "Sesudah", WARNA_SESUDAH)]:
        with kolom:
            fig = px.histogram(data, x=var, nbins=15, marginal="box", title=judul,
                               color_discrete_sequence=[warna])
            tampil(fig)
    st.subheader("Korelasi antarvariabel")
    a, b = st.columns(2)
    with a:
        tampil(heatmap(df_prov[FITUR].corr(), "Sebelum"))
    with b:
        tampil(heatmap(df_scaled[FITUR].corr(), "Sesudah"))
    st.subheader("Statistika deskriptif")
    for judul, data in [("Sebelum (data asli)", df_prov), ("Sesudah (log1p + StandardScaler)", df_scaled)]:
        stat = data[FITUR].describe().loc[["mean", "50%", "std", "min", "max"]].T
        stat.columns = ["Mean", "Median", "Std", "Min", "Max"]
        st.markdown(f"**{judul}**")
        tabel(stat.round(2))

elif halaman == "PCA":
    msa, kmo, chi, p = kmo_bartlett(df_scaled[FITUR].to_numpy())
    st.subheader("Uji asumsi")
    a, b, c = st.columns(3)
    a.metric("KMO keseluruhan", f"{kmo:.3f}", "Layak" if kmo >= 0.5 else "Kurang layak",
             delta_color="off")
    b.metric("Bartlett chi-square", f"{chi:.3f}")
    c.metric("Bartlett p-value", f"{p:.3e}")
    tabel(pd.DataFrame({"Variabel": FITUR, "MSA (KMO)": msa.round(3)}), hide_index=True)

    st.subheader("Eigenvalue dan varians")
    nama_pc = [f"PC{i + 1}" for i in range(len(FITUR))]
    kum = rasio.cumsum() * 100
    tabel(pd.DataFrame({"Komponen": nama_pc, "Eigenvalue": eigen.round(3),
                        "Varians (%)": (rasio * 100).round(2),
                        "Kumulatif (%)": kum.round(2)}), hide_index=True)
    a, b = st.columns(2)
    with a:
        fig = garis(nama_pc, eigen, "Scree Plot", "Komponen", "Eigenvalue")
        fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Kaiser = 1")
        tampil(fig)
    with b:
        fig = garis(nama_pc, kum, "Varians Kumulatif", "Komponen", "%", WARNA_SESUDAH)
        fig.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="Target 80%")
        tampil(fig)

    st.subheader("Loading factor (2 komponen)")
    tampil(heatmap(loading, "Loading Factor"))
    st.subheader("Posisi provinsi pada PC1–PC2")
    tampil(peta_klaster(df_pca))
    tabel(df_pca.round(3), hide_index=True)

elif halaman == "Klasterisasi":
    teks = st.toggle("Tampilkan nama provinsi di grafik", True)
    ev = evaluasi_k(X)
    t_km, t_h, t_g, t_d = st.tabs(list(METODE))
    with t_km:
        a, b = st.columns(2)
        with a:
            tampil(garis(ev["k"], ev["Inertia"], "Elbow Method", "k", "Inertia"))
        with b:
            tampil(garis(ev["k"], ev["Sil. K-Means"], "Silhouette", "k", "Silhouette", WARNA_SESUDAH))
        tabel(ev[["k", "Inertia", "Sil. K-Means"]].round(3), hide_index=True)
        tampil(peta_klaster(df_hasil, "KMeans", centroids, f"K-Means (k = {k_km})", teks))
    with t_h:
        sil = sil_hierarchical(X, metode_linkage)
        tampil(garis(K_RANGE, sil, "Silhouette", "k", "Silhouette", WARNA_SESUDAH))
        fig = ff.create_dendrogram(X, labels=df_pca["Provinsi"].tolist(),
                                   linkagefun=lambda _: linkage(X, method=metode_linkage))
        fig.update_layout(title=f"Dendrogram ({metode_linkage})", height=550, autosize=True)
        fig.layout.width = None
        fig.update_xaxes(tickangle=-90, range=[0, 10 * len(df_pca)])
        tampil(fig)
        tampil(peta_klaster(df_hasil, "Hierarchical",
                            judul=f"Hierarchical {metode_linkage} (k = {k_hier})", label_teks=teks))
    with t_g:
        fig = px.line(ev, x="k", y=["AIC", "BIC"], markers=True, title="AIC dan BIC")
        tampil(fig)
        tabel(ev[["k", "AIC", "BIC", "Sil. GMM"]].round(3), hide_index=True)
        st.caption("Default k = 3: BIC mencapai minimum lokal pertama dengan Silhouette yang masih "
                   "baik. Pada k lebih besar, AIC/BIC turun lagi tetapi Silhouette anjlok dan "
                   "model berisiko overfitting.")
        tampil(peta_klaster(df_hasil, "GMM", judul=f"GMM (k = {k_gmm})", label_teks=teks))
        tabel(pd.DataFrame({"Provinsi": df_pca["Provinsi"], "Klaster": label["GMM"],
                            "Probabilitas": prob_gmm.round(3)}), hide_index=True)
    with t_d:
        jarak, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
        fig = garis(np.arange(len(X)), np.sort(jarak[:, -1]), "k-Distance Plot",
                    "Observasi (diurutkan)", f"Jarak ke tetangga ke-{min_samples}")
        fig.add_hline(y=eps, line_dash="dash", line_color="red", annotation_text=f"eps = {eps}")
        tampil(fig)
        baris = []
        for e in [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]:
            s = skor_klaster(X, DBSCAN(eps=e, min_samples=min_samples).fit_predict(X))
            baris.append({"eps": e, "Jumlah_Klaster": s["Jumlah_Klaster"], "Noise": s["Noise"],
                          "Silhouette (non-noise)": s["Silhouette (↑)"]})
        tabel(pd.DataFrame(baris).round(3), hide_index=True)
        tampil(peta_klaster(df_hasil, "DBSCAN",
                            judul=f"DBSCAN (eps = {eps}, min_samples = {min_samples})",
                            label_teks=teks))
        noise = df_pca.loc[label["DBSCAN"] == -1, "Provinsi"]
        st.write("**Provinsi noise:**", ", ".join(noise) if len(noise) else "tidak ada")

elif halaman == "Perbandingan Metode":
    st.subheader("Evaluasi kuantitatif")
    tabel(df_eval.round(3), hide_index=True)
    st.caption("Silhouette dan CHI makin tinggi makin baik, DBI makin rendah makin baik. "
               "Skor DBSCAN hanya dihitung pada data non-noise.")
    kolom_ui = st.columns(2)
    for i, (nama, col) in enumerate(METODE.items()):
        with kolom_ui[i % 2]:
            tampil(peta_klaster(df_hasil, col, judul=nama, label_teks=False, tinggi=400))
    st.subheader("Kesamaan antar metode (Adjusted Rand Index)")
    ari = pd.DataFrame([[adjusted_rand_score(label[a], label[b]) for b in METODE.values()]
                        for a in METODE.values()], index=list(METODE), columns=list(METODE))
    tampil(heatmap(ari, "ARI", "Blues", 0, 1))
    st.subheader("Label klaster per provinsi")
    anggota = df_hasil[["Provinsi", *METODE.values()]]
    tabel(anggota, hide_index=True)
    st.download_button("Unduh hasil klaster (CSV)", anggota.to_csv(index=False),
                       "hasil_klaster.csv", "text/csv")

else:
    nama = st.selectbox("Metode", list(METODE))
    col = METODE[nama]
    lab = label[col]
    st.subheader("Profil klaster (rata-rata nilai asli)")
    profil = df_prov[FITUR].groupby(lab).mean().round(2)
    profil.insert(0, "Jumlah_Provinsi", lab.value_counts().sort_index())
    profil.index = [nama_klaster(k) for k in profil.index]
    tabel(profil)
    for k in sorted(lab.unique()):
        st.markdown(f"**{nama_klaster(k)}:** {', '.join(df_prov.loc[lab == k, 'Provinsi'])}")

    var = st.selectbox("Sebaran per klaster", FITUR)
    d = pd.DataFrame({"Klaster": lab.map(nama_klaster), var: df_prov[var],
                      "Provinsi": df_prov["Provinsi"]}).sort_values("Klaster")
    tampil(px.box(d, x="Klaster", y=var, color="Klaster", points="all", hover_name="Provinsi"))

    st.subheader("MANOVA dan ANOVA satu arah")
    uji = df_scaled.assign(Klaster=lab)
    uji = uji[uji["Klaster"] != -1]
    if uji["Klaster"].nunique() < 2:
        st.warning("Minimal butuh 2 klaster untuk uji statistik. Ubah parameter di sidebar.")
    else:
        try:
            hasil = MANOVA.from_formula(f"{' + '.join(FITUR)} ~ C(Klaster)", data=uji).mv_test()
            st.markdown("**MANOVA (pengaruh klaster)**")
            tabel(hasil.results["C(Klaster)"]["stat"].astype(float).round(4))
        except (ValueError, np.linalg.LinAlgError) as e:
            st.warning(f"MANOVA tidak bisa dihitung: {e}")
        baris = []
        for v in FITUR:
            f, p = f_oneway(*[g[v].to_numpy() for _, g in uji.groupby("Klaster")])
            baris.append({"Variabel": v, "F_Stat": round(f, 3), "p_value": f"{p:.4e}",
                          "Signifikan": "Ya" if p < ALPHA else "Tidak"})
        tabel(pd.DataFrame(baris), hide_index=True)
        st.caption("Klaster dibentuk dari variabel yang sama dengan yang diuji, sehingga p-value "
                   "cenderung optimistis. Gunakan untuk melihat variabel pembeda, bukan sebagai "
                   "validasi independen. Asumsi normalitas dan homogenitas belum diuji.")
