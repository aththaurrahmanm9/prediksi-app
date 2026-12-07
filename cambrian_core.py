"""Logika inti Cambrian Explorer.

Modul ini sengaja tidak bergantung pada Streamlit supaya mudah diuji dan
dipakai ulang (mis. di notebook Colab). Alur umumnya:

    CSV PBDB -> read_pbdb_csv -> prepare_occurrences -> build_matrix
             -> transform_matrix -> cluster_both -> evaluate / plot
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)

# --------------------------------------------------------------------------- #
# Konstanta
# --------------------------------------------------------------------------- #
TAXON_RANKS = ["phylum", "class", "order", "family", "genus"]

# Batas umur periode Kambrium (juta tahun lalu), mengikuti pengaturan umum PBDB.
CAMBRIAN_OLDEST_MA = 541.0
CAMBRIAN_YOUNGEST_MA = 485.4

# PBDB bisa mengekspor dengan vocabulary "pbdb" (nama kolom panjang) maupun
# "compact" (singkatan). Peta di bawah menyeragamkan keduanya.
COLUMN_ALIASES = {
    "collection_no": ["collection_no", "cid"],
    "accepted_name": ["accepted_name", "tna", "identified_name", "idn"],
    "phylum": ["phylum", "phl"],
    "class": ["class", "cll"],
    "order": ["order", "odl"],
    "family": ["family", "fml"],
    "genus": ["genus", "gnl"],
    "early_interval": ["early_interval", "oei"],
    "max_ma": ["max_ma", "eag"],
    "min_ma": ["min_ma", "lag"],
    "lat": ["lat"],
    "lng": ["lng", "lon", "long"],
    "cc": ["cc", "country"],
}
HEADER_MARKERS = {"collection_no", "occurrence_no", "cid", "oid"}

TRANSFORMS = {
    "Hellinger (disarankan)": "hellinger",
    "Proporsi relatif": "proportion",
    "Presence/Absence": "binary",
}


# --------------------------------------------------------------------------- #
# 1. Membaca & membersihkan data
# --------------------------------------------------------------------------- #
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah nama kolom PBDB (pbdb/compact) menjadi nama standar."""
    lower = {c.lower(): c for c in df.columns}
    rename: dict[str, str] = {}
    for std, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower and lower[alias] not in rename:
                rename[lower[alias]] = std
                break
    return df.rename(columns=rename)


def read_pbdb_csv(raw: bytes) -> pd.DataFrame:
    """Baca CSV unduhan PBDB, termasuk yang punya baris metadata di atasnya."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines[:300]):
        tokens = {t.strip().strip('"').lower() for t in line.split(",")}
        if tokens & HEADER_MARKERS:
            start = i
            break

    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), low_memory=False)
    return standardize_columns(df)


def _clean_taxon(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    bad = s.isin(["", "nan", "None", "NaN"]) | s.str.upper().str.startswith("NO_")
    return s.where(~bad, np.nan)


def prepare_occurrences(
    df: pd.DataFrame, cambrian_only: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """Validasi kolom, saring umur Kambrium, bersihkan nama takson.

    Return: (tabel okupansi bersih, daftar tingkat taksonomi yang tersedia).
    """
    if "collection_no" not in df.columns:
        raise ValueError(
            "Kolom 'collection_no' tidak ditemukan. Unduh data PBDB sebagai "
            "'Occurrences' agar setiap baris punya nomor koleksi."
        )
    ranks = [r for r in TAXON_RANKS if r in df.columns]
    if not ranks:
        raise ValueError(
            "Tidak ada kolom taksonomi (phylum/class/order/family/genus). "
            "Saat mengunduh dari PBDB, aktifkan opsi 'Taxonomy' / show=class."
        )

    occ = df.dropna(subset=["collection_no"]).copy()
    for col in ("max_ma", "min_ma", "lat", "lng"):
        if col in occ.columns:
            occ[col] = pd.to_numeric(occ[col], errors="coerce")

    if cambrian_only and {"max_ma", "min_ma"} <= set(occ.columns):
        occ = occ[
            (occ["max_ma"] <= CAMBRIAN_OLDEST_MA)
            & (occ["min_ma"] >= CAMBRIAN_YOUNGEST_MA)
        ]

    for r in ranks:
        occ[r] = _clean_taxon(occ[r])
    return occ, ranks


def collection_info(occ: pd.DataFrame) -> pd.DataFrame:
    """Metadata per koleksi (koordinat, interval, negara) bila tersedia."""
    cols = [c for c in ("lat", "lng", "early_interval", "cc", "max_ma", "min_ma")
            if c in occ.columns]
    if not cols:
        return pd.DataFrame(index=occ["collection_no"].unique())
    return occ.groupby("collection_no")[cols].first()


# --------------------------------------------------------------------------- #
# 2. Matriks koleksi x takson
# --------------------------------------------------------------------------- #
def build_matrix(
    occ: pd.DataFrame,
    rank: str,
    min_taxa_per_collection: int = 3,
    min_collections_per_taxon: int = 3,
    max_taxa: int = 200,
    max_collections: int = 3000,
    seed: int = 42,
) -> pd.DataFrame:
    """Matriks jumlah okupansi: baris = koleksi fosil, kolom = takson."""
    sub = occ.dropna(subset=[rank])
    counts = sub.groupby(["collection_no", rank]).size().unstack(fill_value=0)

    # Buang takson yang terlalu jarang, lalu batasi ke N takson tersering.
    n_coll_per_taxon = (counts > 0).sum(axis=0)
    counts = counts.loc[:, n_coll_per_taxon >= min_collections_per_taxon]
    if counts.shape[1] > max_taxa:
        keep = counts.sum(axis=0).sort_values(ascending=False).index[:max_taxa]
        counts = counts[keep]

    # Buang koleksi yang terlalu miskin takson (tidak informatif).
    counts = counts[(counts > 0).sum(axis=1) >= min_taxa_per_collection]
    counts = counts.loc[:, counts.sum(axis=0) > 0]

    if len(counts) > max_collections:
        counts = counts.sample(max_collections, random_state=seed).sort_index()
    return counts


def transform_matrix(counts: pd.DataFrame, method: str) -> pd.DataFrame:
    """Ubah jumlah okupansi menjadi komposisi yang layak dibandingkan."""
    if method == "binary":
        return (counts > 0).astype(float)
    rel = counts.div(counts.sum(axis=1), axis=0)
    if method == "hellinger":
        return np.sqrt(rel)
    return rel


# --------------------------------------------------------------------------- #
# 3. Clustering & evaluasi
# --------------------------------------------------------------------------- #
def align_labels(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Samakan penomoran cluster `other` dengan `reference` (Hungarian).

    Nomor cluster antar algoritma bersifat sembarang; penyelarasan ini hanya
    mempermudah pembacaan warna dan TIDAK mengubah pengelompokan.
    """
    table = pd.crosstab(other, reference)
    rows, cols = linear_sum_assignment(-table.values)
    mapping = {table.index[r]: table.columns[c] for r, c in zip(rows, cols)}
    # Cluster yang tidak terpasangkan (jika jumlah berbeda) diberi nomor baru.
    nxt = int(max(reference.max(), other.max())) + 1
    for lab in table.index:
        if lab not in mapping:
            mapping[lab] = nxt
            nxt += 1
    return np.array([mapping[x] for x in other])


def run_kmeans(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def run_hierarchical(X: np.ndarray, k: int, method: str = "ward") -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage=method).fit_predict(X)


def cluster_both(
    X: np.ndarray, k: int, linkage_method: str = "ward", seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Jalankan K-Means dan Hierarchical; label HC diselaraskan ke K-Means."""
    km = run_kmeans(X, k, seed)
    hc = align_labels(km, run_hierarchical(X, k, linkage_method))
    return km, hc


def evaluate(X: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """(Silhouette Score, Davies-Bouldin Index); NaN jika tidak terdefinisi."""
    n_labels = len(set(labels))
    if n_labels < 2 or n_labels > len(labels) - 1:
        return float("nan"), float("nan")
    return (
        float(silhouette_score(X, labels)),
        float(davies_bouldin_score(X, labels)),
    )


def compare_algorithms(
    X: np.ndarray, km: np.ndarray, hc: np.ndarray
) -> pd.DataFrame:
    rows = []
    for name, lab in (("K-Means", km), ("Hierarchical", hc)):
        sil, dbi = evaluate(X, lab)
        rows.append(
            {
                "Algoritma": name,
                "Jumlah cluster": len(set(lab)),
                "Silhouette Score (↑)": sil,
                "Davies-Bouldin Index (↓)": dbi,
            }
        )
    return pd.DataFrame(rows)


def sweep_k(
    X: np.ndarray, k_min: int, k_max: int, linkage_method: str, seed: int
) -> pd.DataFrame:
    """Skor kedua algoritma untuk berbagai nilai k (membantu memilih k)."""
    rows = []
    for k in range(k_min, k_max + 1):
        for name, lab in (
            ("K-Means", run_kmeans(X, k, seed)),
            ("Hierarchical", run_hierarchical(X, k, linkage_method)),
        ):
            sil, dbi = evaluate(X, lab)
            rows.append(
                {"k": k, "Algoritma": name, "Silhouette": sil, "Davies-Bouldin": dbi}
            )
    return pd.DataFrame(rows)


def agreement(km: np.ndarray, hc: np.ndarray) -> float:
    """Adjusted Rand Index: 1 = identik, ~0 = acak."""
    return float(adjusted_rand_score(km, hc))


# --------------------------------------------------------------------------- #
# 4. Bahan visualisasi
# --------------------------------------------------------------------------- #
def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_comp = max(1, min(2, X.shape[0], X.shape[1]))
    pca = PCA(n_components=n_comp, random_state=0)
    coords = pca.fit_transform(X)
    ratio = pca.explained_variance_ratio_
    if n_comp == 1:
        coords = np.column_stack([coords, np.zeros(len(coords))])
        ratio = np.append(ratio, 0.0)
    return coords, ratio


def composition_by_cluster(
    comp_counts: pd.DataFrame, labels: pd.Series, top_n: int = 10
) -> pd.DataFrame:
    """Rata-rata proporsi takson per cluster (baris = cluster, kolom = takson).

    Tiap koleksi dihitung setara (proporsi dulu, baru dirata-rata) supaya
    koleksi besar tidak mendominasi komposisi cluster.
    """
    totals = comp_counts.sum(axis=1).replace(0, np.nan)
    rel = comp_counts.div(totals, axis=0)
    mean_by_cluster = rel.groupby(labels.values).mean().fillna(0.0)

    top = rel.mean().sort_values(ascending=False).index[:top_n]
    out = mean_by_cluster[top].copy()
    others = mean_by_cluster.drop(columns=top, errors="ignore").sum(axis=1)
    if (others > 1e-9).any():
        out["Lainnya"] = others
    return out


def plot_dendrogram(X: np.ndarray, ids, method: str, k: int, max_leaves: int = 40):
    """Dendrogram (matplotlib). Garis merah = pemotongan pada k cluster."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = X.shape[0]
    Z = linkage(X, method=method)
    cut = None
    if 2 <= k < n:
        cut = float((Z[-(k - 1), 2] + Z[-k, 2]) / 2)

    fig, ax = plt.subplots(figsize=(11, 5))
    kwargs = dict(color_threshold=cut, above_threshold_color="#888888")
    if n > max_leaves:
        dendrogram(Z, ax=ax, truncate_mode="lastp", p=max_leaves,
                   show_leaf_counts=True, leaf_rotation=90, leaf_font_size=8, **kwargs)
        ax.set_xlabel(f"Cabang digabung; angka dalam kurung = jumlah koleksi ({n} total)")
    else:
        dendrogram(Z, ax=ax, labels=[str(i) for i in ids], leaf_rotation=90,
                   leaf_font_size=8, **kwargs)
        ax.set_xlabel("collection_no")
    if cut is not None:
        ax.axhline(cut, color="red", ls="--", lw=1, label=f"Potongan k = {k}")
        ax.legend(loc="upper right")
    ax.set_ylabel("Jarak antar cluster")
    ax.set_title(f"Dendrogram Hierarchical Clustering (linkage = {method})")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
