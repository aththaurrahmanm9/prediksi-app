"""Cambrian Explorer — eksplorasi kemiripan komposisi organisme laut Kambrium.

Jalankan:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import cambrian_core as cc
from demo_data import make_demo_data

st.set_page_config(page_title="Cambrian Explorer", page_icon="🐚", layout="wide")

PALETTE = px.colors.qualitative.Dark24
PBDB_URL = (
    "https://paleobiodb.org/data1.2/occs/list.csv"
    "?interval=Cambrian&show=class,coords,loc&vocab=pbdb"
)


# --------------------------------------------------------------------------- #
# Fungsi ber-cache (supaya slider tidak memicu hitung ulang yang berat)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Membaca CSV…")
def load_csv(raw: bytes) -> pd.DataFrame:
    return cc.read_pbdb_csv(raw)


@st.cache_data
def load_demo() -> pd.DataFrame:
    return make_demo_data()


@st.cache_data(show_spinner="Menyiapkan data…")
def prepare(df: pd.DataFrame, cambrian_only: bool):
    return cc.prepare_occurrences(df, cambrian_only)


@st.cache_data(show_spinner="Menjalankan K-Means & Hierarchical…")
def cluster(X: np.ndarray, k: int, linkage_method: str, seed: int):
    return cc.cluster_both(X, k, linkage_method, seed)


@st.cache_data(show_spinner="Menghitung skor untuk berbagai k…")
def sweep(X: np.ndarray, k_min: int, k_max: int, linkage_method: str, seed: int):
    return cc.sweep_k(X, k_min, k_max, linkage_method, seed)


@st.cache_data(show_spinner="Memvalidasi cluster dengan Random Forest…")
def validate_clusters(X: np.ndarray, lab: np.ndarray, seed: int):
    """Latih Random Forest untuk memprediksi label cluster (cross-validation).

    Mengembalikan confusion matrix, kurva ROC one-vs-rest, dan akurasi CV.
    Hasil None bila ada cluster yang terlalu kecil untuk cross-validation.
    """
    lab = np.asarray(lab).astype(int)
    classes = np.unique(lab)
    min_size = int(np.bincount(lab)[classes].min())
    n_splits = min(5, min_size)
    if n_splits < 2:
        return None

    clf = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, X, lab, cv=cv, method="predict_proba")
    pred = classes[proba.argmax(axis=1)]

    cm = confusion_matrix(lab, pred, labels=classes)
    roc = {}
    for i, c in enumerate(classes):
        y_bin = (lab == c).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, proba[:, i])
        roc[int(c)] = (fpr, tpr, float(auc(fpr, tpr)))
    return {
        "classes": classes,
        "cm": cm,
        "roc": roc,
        "accuracy": float(accuracy_score(lab, pred)),
        "macro_auc": float(np.mean([v[2] for v in roc.values()])),
        "n_splits": n_splits,
    }


def cname(i: int) -> str:
    return f"Cluster {i + 1}"


def cluster_color_map(k: int) -> dict[str, str]:
    return {cname(i): PALETTE[i % len(PALETTE)] for i in range(k)}


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🐚 Cambrian Explorer")

st.sidebar.header("1. Data")
uploaded = st.sidebar.file_uploader("Unggah CSV dari PBDB", type=["csv"])
use_demo = st.sidebar.checkbox("Pakai data contoh (sintetis)", value=False)

st.sidebar.header("2. Pra-pemrosesan")
cambrian_only = st.sidebar.checkbox(
    "Hanya umur Kambrium (541–485,4 Ma)", value=True,
    help="Dipakai jika kolom max_ma & min_ma ada. Matikan bila CSV sudah disaring di PBDB.",
)
min_taxa = st.sidebar.slider("Min. takson per koleksi", 1, 10, 3,
                             help="Koleksi dengan takson lebih sedikit dibuang.")
min_colls = st.sidebar.slider("Min. koleksi per takson", 1, 10, 3,
                              help="Takson yang terlalu jarang muncul dibuang.")
max_taxa = st.sidebar.slider("Maks. jumlah takson (fitur)", 20, 1000, 200, step=10)
max_colls = st.sidebar.number_input("Maks. koleksi dianalisis (sampling acak)",
                                    min_value=100, max_value=10000, value=3000, step=100)
transform_label = st.sidebar.selectbox("Transformasi komposisi", list(cc.TRANSFORMS))

st.sidebar.header("3. Clustering")
k = st.sidebar.slider("Jumlah cluster (k)", 2, 12, 4)
linkage_method = st.sidebar.selectbox(
    "Linkage Hierarchical", ["ward", "average", "complete"],
    help="Ward meminimalkan ragam dalam cluster dan umumnya paling seimbang.",
)
seed = st.sidebar.number_input("Random seed (K-Means)", 0, 9999, 42)

# --------------------------------------------------------------------------- #
# Muat data
# --------------------------------------------------------------------------- #
st.title("Cambrian Explorer")
st.caption(
    "Bandingkan kemiripan komposisi organisme laut antar koleksi fosil Kambrium "
    "dengan K-Means dan Hierarchical Clustering — tanpa analisis manual."
)

if uploaded is None and not use_demo:
    st.info("Unggah CSV PBDB di panel kiri, atau centang **Pakai data contoh** untuk mencoba.")
    with st.expander("Cara mengunduh data dari PBDB", expanded=True):
        st.markdown(
            f"""
1. Buka [paleobiodb.org](https://paleobiodb.org) → **Download** → format **CSV**, jenis data **Occurrences**.
2. Filter *Time* = **Cambrian**, lalu aktifkan keluaran **Taxonomy** (phylum–genus) dan **Coordinates**.
3. Unduh, lalu unggah berkas di sini. Alternatif lewat API (contoh, cek dokumentasi PBDB bila berubah):

`{PBDB_URL}`

**Kolom yang dibutuhkan:** `collection_no` + minimal satu kolom taksonomi
(`phylum`, `class`, `order`, `family`, `genus`). Kolom `max_ma`, `min_ma`, `lat`, `lng`
bersifat opsional (untuk penyaringan umur dan peta).
"""
        )
    st.stop()

try:
    raw_df = load_demo() if (use_demo and uploaded is None) else load_csv(uploaded.getvalue())
    occ, ranks = prepare(raw_df, cambrian_only)
except Exception as exc:  # noqa: BLE001 — tampilkan pesan ramah ke pengguna
    st.error(f"Gagal memproses berkas: {exc}")
    st.stop()

if use_demo and uploaded is None:
    st.warning("Memakai **data sintetis** untuk demo — bukan data fosil asli.")
if occ.empty:
    st.error("Tidak ada baris tersisa setelah penyaringan umur Kambrium. "
             "Coba matikan opsi 'Hanya umur Kambrium'.")
    st.stop()

analysis_rank = st.sidebar.selectbox(
    "Tingkat taksonomi untuk clustering", ranks,
    index=ranks.index("genus") if "genus" in ranks else len(ranks) - 1,
    help="Genus memberi resolusi terbaik; family/class lebih padat dan stabil.",
)

counts = cc.build_matrix(occ, analysis_rank, min_taxa, min_colls, max_taxa,
                         int(max_colls), int(seed))
if counts.shape[0] <= k or counts.shape[1] < 2:
    st.error(
        f"Data tersisa terlalu sedikit ({counts.shape[0]} koleksi × {counts.shape[1]} takson) "
        f"untuk k = {k}. Longgarkan filter di panel kiri atau kecilkan k."
    )
    st.stop()

X_df = cc.transform_matrix(counts, cc.TRANSFORMS[transform_label])
X = X_df.values
ids = X_df.index

km_lab, hc_lab = cluster(X, k, linkage_method, int(seed))
coords, ratio = cc.pca_2d(X)
info = cc.collection_info(occ).reindex(ids)

comp_default = ranks.index("class") if "class" in ranks else ranks.index(analysis_rank)
comp_rank = st.sidebar.selectbox(
    "Tingkat taksonomi untuk komposisi", ranks, index=comp_default,
    help="Class/phylum biasanya paling mudah dibaca (mis. Trilobita vs Brachiopoda).",
)
top_n = st.sidebar.slider("Jumlah takson teratas pada grafik komposisi", 5, 20, 10)
max_leaves = st.sidebar.slider("Daun dendrogram (jika data besar)", 20, 100, 40)

richness = (counts > 0).sum(axis=1)
dominant = counts.idxmax(axis=1)

tab_data, tab_cluster, tab_comp, tab_dendro, tab_eval, tab_dl = st.tabs(
    ["Data", "Kelompok fosil", "Komposisi cluster", "Dendrogram", "Evaluasi", "Unduh"]
)

# --------------------------------------------------------------------------- #
# Tab Data
# --------------------------------------------------------------------------- #
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris okupansi (setelah filter umur)", f"{len(occ):,}")
    c2.metric("Koleksi dianalisis", f"{counts.shape[0]:,}")
    c3.metric(f"Takson ({analysis_rank})", f"{counts.shape[1]:,}")
    if {"max_ma", "min_ma"} <= set(occ.columns):
        c4.metric("Rentang umur (Ma)", f"{occ['max_ma'].max():.0f} – {occ['min_ma'].min():.0f}")

    left, right = st.columns(2)
    top_taxa = counts.sum().sort_values(ascending=False).head(15).reset_index()
    top_taxa.columns = [analysis_rank, "Okupansi"]
    fig = px.bar(top_taxa.iloc[::-1], x="Okupansi", y=analysis_rank, orientation="h",
                 title=f"15 {analysis_rank} paling sering muncul")
    left.plotly_chart(fig, width="stretch")
    fig = px.histogram(richness, nbins=20, labels={"value": "Takson per koleksi"},
                       title="Sebaran kekayaan takson per koleksi")
    fig.update_layout(showlegend=False, yaxis_title="Jumlah koleksi")
    right.plotly_chart(fig, width="stretch")

    st.subheader("Matriks koleksi × takson (jumlah okupansi)")
    st.dataframe(counts.head(50), width="stretch")
    st.caption(f"Ditampilkan 50 baris pertama. Transformasi yang dipakai untuk clustering: "
               f"**{transform_label}**.")

# --------------------------------------------------------------------------- #
# Tab Kelompok fosil
# --------------------------------------------------------------------------- #
with tab_cluster:
    st.markdown(
        "Setiap titik adalah satu koleksi fosil, diproyeksikan ke dua sumbu utama (PCA). "
        "Titik yang berdekatan memiliki komposisi organisme yang mirip. "
        "Nomor cluster Hierarchical sudah diselaraskan dengan K-Means agar warnanya sebanding."
    )
    cmap = cluster_color_map(k)
    order = [cname(i) for i in range(k)]
    base = pd.DataFrame({
        "collection_no": ids, "PC1": coords[:, 0], "PC2": coords[:, 1],
        "Takson per koleksi": richness.values, "Takson dominan": dominant.values,
    })
    cols = st.columns(2)
    for col, name, lab in ((cols[0], "K-Means", km_lab), (cols[1], "Hierarchical", hc_lab)):
        d = base.assign(Cluster=[cname(int(x)) for x in lab])
        fig = px.scatter(
            d, x="PC1", y="PC2", color="Cluster", color_discrete_map=cmap,
            category_orders={"Cluster": order},
            hover_data=["collection_no", "Takson per koleksi", "Takson dominan"],
            title=f"{name} (k = {k})",
        )
        fig.update_layout(legend_title_text="")
        fig.update_xaxes(title=f"PC1 ({ratio[0]:.0%} ragam)")
        fig.update_yaxes(title=f"PC2 ({ratio[1]:.0%} ragam)")
        col.plotly_chart(fig, width="stretch")

    sizes = pd.DataFrame({
        "Cluster": [cname(i) for i in range(k)],
        "K-Means": [int((km_lab == i).sum()) for i in range(k)],
        "Hierarchical": [int((hc_lab == i).sum()) for i in range(k)],
    })
    st.subheader("Jumlah koleksi per cluster")
    st.dataframe(sizes, hide_index=True, width="stretch")

    if {"lat", "lng"} <= set(info.columns) and info[["lat", "lng"]].notna().all(axis=1).any():
        st.subheader("Sebaran geografis koleksi")
        algo_map = st.radio("Warnai berdasarkan", ["K-Means", "Hierarchical"],
                            horizontal=True, key="map_algo")
        lab = km_lab if algo_map == "K-Means" else hc_lab
        d = info.assign(Cluster=[cname(int(x)) for x in lab]).reset_index()
        d = d.dropna(subset=["lat", "lng"])
        fig = px.scatter_geo(d, lat="lat", lon="lng", color="Cluster",
                             color_discrete_map=cmap, category_orders={"Cluster": order},
                             hover_name="collection_no", projection="natural earth")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
        st.caption("Koordinat adalah lokasi saat ini, bukan paleokoordinat Kambrium.")

# --------------------------------------------------------------------------- #
# Tab Komposisi
# --------------------------------------------------------------------------- #
with tab_comp:
    algo = st.radio("Algoritma", ["K-Means", "Hierarchical"], horizontal=True, key="comp_algo")
    lab = km_lab if algo == "K-Means" else hc_lab
    labels = pd.Series(lab, index=ids)

    comp_counts = (
        occ.dropna(subset=[comp_rank])
        .groupby(["collection_no", comp_rank]).size().unstack(fill_value=0)
        .reindex(ids, fill_value=0)
    )
    if comp_counts.shape[1] == 0:
        st.warning(f"Tidak ada data pada tingkat {comp_rank}.")
    else:
        comp = cc.composition_by_cluster(comp_counts, labels, top_n)
        n_per = labels.value_counts()
        plot_df = comp.reset_index(names="idx").melt(
            id_vars="idx", var_name=comp_rank, value_name="Proporsi")
        plot_df["Cluster"] = plot_df["idx"].map(lambda i: f"{cname(int(i))} (n={n_per[i]})")
        taxa_order = [c for c in comp.columns if c != "Lainnya"]
        cmap_t = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(taxa_order)}
        cmap_t["Lainnya"] = "#BBBBBB"
        fig = px.bar(plot_df, x="Cluster", y="Proporsi", color=comp_rank,
                     color_discrete_map=cmap_t, category_orders={comp_rank: taxa_order + ["Lainnya"]},
                     title=f"Komposisi rata-rata per cluster ({algo}, tingkat {comp_rank})")
        fig.update_layout(barmode="stack", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Tiap koleksi dihitung setara: proporsi takson dihitung per koleksi, "
                   "lalu dirata-rata dalam cluster.")

        st.subheader("Takson penciri tiap cluster")
        rows = []
        for i in sorted(comp.index):
            top3 = comp.loc[i].drop("Lainnya", errors="ignore").sort_values(ascending=False).head(3)
            rows.append({
                "Cluster": cname(int(i)),
                "Jumlah koleksi": int(n_per[i]),
                "Takson per koleksi (rata-rata)": round(float(richness[labels == i].mean()), 1),
                "Takson dominan": ", ".join(f"{t} ({v:.0%})" for t, v in top3.items()),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Tab Dendrogram
# --------------------------------------------------------------------------- #
with tab_dendro:
    st.markdown(
        "Dendrogram menunjukkan urutan penggabungan koleksi berdasarkan kemiripan komposisi. "
        "**Garis merah putus-putus** adalah ketinggian pemotongan yang menghasilkan "
        f"{k} cluster."
    )
    fig = cc.plot_dendrogram(X, ids, linkage_method, k, max_leaves)
    st.pyplot(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)

# --------------------------------------------------------------------------- #
# Tab Evaluasi
# --------------------------------------------------------------------------- #
with tab_eval:
    result = cc.compare_algorithms(X, km_lab, hc_lab)
    sil_col, dbi_col = "Silhouette Score (↑)", "Davies-Bouldin Index (↓)"

    st.subheader(f"Perbandingan pada k = {k}")
    styled = (result.style
              .format({sil_col: "{:.4f}", dbi_col: "{:.4f}"})
              .highlight_max(subset=[sil_col], color="#c6efce")
              .highlight_min(subset=[dbi_col], color="#c6efce"))
    st.dataframe(styled, hide_index=True, width="stretch")
    st.caption("Hijau = lebih baik. Silhouette: makin tinggi makin baik (maks. 1). "
               "Davies-Bouldin: makin rendah makin baik (min. 0).")

    g1, g2 = st.columns(2)
    for col, metric in ((g1, sil_col), (g2, dbi_col)):
        fig = px.bar(result, x="Algoritma", y=metric, color="Algoritma", text_auto=".3f",
                     color_discrete_sequence=["#1f77b4", "#ff7f0e"], title=metric)
        fig.update_layout(showlegend=False, yaxis_title=None)
        col.plotly_chart(fig, width="stretch")

    sil = dict(zip(result["Algoritma"], result[sil_col]))
    dbi = dict(zip(result["Algoritma"], result[dbi_col]))
    if not any(np.isnan(v) for v in [*sil.values(), *dbi.values()]):
        sil_w = max(sil, key=sil.get)
        dbi_w = min(dbi, key=dbi.get)
        if sil_w == dbi_w:
            msg = f"Kedua metrik sama-sama menunjuk **{sil_w}** sebagai pengelompokan yang lebih baik pada k = {k}."
        else:
            msg = (f"Metrik tidak sepakat: Silhouette lebih baik pada **{sil_w}**, "
                   f"Davies-Bouldin lebih baik pada **{dbi_w}**. Pertimbangkan juga "
                   "interpretasi biologis cluster di tab Komposisi.")
        st.info(msg)

    ari = cc.agreement(km_lab, hc_lab)
    st.metric("Kesepakatan K-Means vs Hierarchical (Adjusted Rand Index)", f"{ari:.3f}",
              help="1 = pengelompokan identik; mendekati 0 = tidak ada kesesuaian di luar kebetulan.")

    st.subheader("Memilih jumlah cluster (k)")
    k_max = min(10, counts.shape[0] - 1)
    if k_max < 2:
        st.info("Data terlalu sedikit untuk membandingkan beberapa nilai k.")
    else:
        sw = sweep(X, 2, k_max, linkage_method, int(seed))
        h1, h2 = st.columns(2)
        for col, metric, note in ((h1, "Silhouette", "↑ lebih baik"),
                                  (h2, "Davies-Bouldin", "↓ lebih baik")):
            fig = px.line(sw, x="k", y=metric, color="Algoritma", markers=True,
                          title=f"{metric} ({note})")
            fig.add_vline(x=k, line_dash="dash", line_color="red")
            fig.update_xaxes(dtick=1)
            fig.update_layout(legend_title_text="")
            col.plotly_chart(fig, width="stretch")
        st.caption("Garis merah = k yang sedang dipakai. Cari k dengan Silhouette tinggi dan "
                   "Davies-Bouldin rendah, lalu cek apakah cluster masuk akal secara biologis.")

    # ----------------------------------------------------------------------- #
    # Validasi separabilitas: Confusion Matrix & ROC-AUC
    # ----------------------------------------------------------------------- #
    st.divider()
    st.subheader("Validasi separabilitas cluster: Confusion Matrix & ROC-AUC")
    st.caption(
        "Label cluster dipakai sebagai target, lalu Random Forest dilatih untuk memprediksinya "
        "dengan cross-validation. Hasilnya menunjukkan **seberapa jelas cluster dapat dibedakan "
        "satu sama lain**, bukan akurasi terhadap label fosil yang sebenarnya (clustering tidak "
        "punya label asli). Karena label berasal dari data yang sama, nilainya cenderung "
        "optimistis; gunakan sebagai pelengkap Silhouette dan Davies-Bouldin."
    )
    algo_val = st.radio("Label cluster dari", ["K-Means", "Hierarchical"],
                        horizontal=True, key="val_algo")
    lab_val = km_lab if algo_val == "K-Means" else hc_lab
    val = validate_clusters(X, np.asarray(lab_val), int(seed))

    if val is None:
        st.info("Ada cluster dengan kurang dari 2 koleksi, sehingga cross-validation tidak "
                "dapat dijalankan. Kecilkan k atau longgarkan filter data.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi cross-validation", f"{val['accuracy']:.3f}")
        m2.metric("Rata-rata AUC (one-vs-rest)", f"{val['macro_auc']:.3f}",
                  help="1 = cluster terpisah sempurna; 0,5 = setara tebakan acak.")
        m3.metric("Jumlah lipatan (fold)", f"{val['n_splits']}")

        v1, v2 = st.columns(2)
        names = [cname(int(c)) for c in val["classes"]]
        cm_df = pd.DataFrame(val["cm"], index=names, columns=names)
        fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Prediksi", y="Cluster sebenarnya", color="Jumlah"),
                        title=f"Confusion matrix ({algo_val})")
        v1.plotly_chart(fig, width="stretch")

        fig = go.Figure()
        for c in val["classes"]:
            fpr, tpr, a = val["roc"][int(c)]
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{cname(int(c))} (AUC = {a:.2f})",
                line=dict(color=PALETTE[int(c) % len(PALETTE)]),
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak",
                                 line=dict(color="gray", dash="dash")))
        fig.update_layout(title=f"Kurva ROC one-vs-rest ({algo_val})",
                          xaxis_title="False positive rate",
                          yaxis_title="True positive rate",
                          legend_title_text="")
        v2.plotly_chart(fig, width="stretch")
        st.caption("Confusion matrix: baris = cluster hasil algoritma, kolom = prediksi "
                   "Random Forest. Angka besar di diagonal berarti cluster mudah dibedakan.")

# --------------------------------------------------------------------------- #
# Tab Unduh
# --------------------------------------------------------------------------- #
with tab_dl:
    out = pd.DataFrame({
        "collection_no": ids,
        "cluster_kmeans": km_lab + 1,
        "cluster_hierarchical": hc_lab + 1,
        "pc1": coords[:, 0], "pc2": coords[:, 1],
        "takson_per_koleksi": richness.values,
        "takson_dominan": dominant.values,
    })
    out = out.merge(info.reset_index(), on="collection_no", how="left")
    st.subheader("Hasil pengelompokan per koleksi")
    st.dataframe(out.head(100), hide_index=True, width="stretch")
    d1, d2 = st.columns(2)
    d1.download_button("Unduh hasil cluster (CSV)", out.to_csv(index=False).encode("utf-8"),
                       "hasil_cluster_cambrian.csv", "text/csv")
    d2.download_button("Unduh evaluasi (CSV)", result.to_csv(index=False).encode("utf-8"),
                       "evaluasi_cambrian.csv", "text/csv")
    st.caption(
        f"Parameter: tingkat={analysis_rank}, transformasi={transform_label}, k={k}, "
        f"linkage={linkage_method}, seed={int(seed)}."
    )
