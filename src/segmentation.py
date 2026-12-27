"""Core functions for the customer-segmentation pipeline (K-means on survey data).

The survey has two sections answered on a 1-5 Likert scale:
  * Relational marketing (16 items, 4 dimensions)
  * Service quality, perception-only SERVQUAL (22 items, 5 dimensions)
Each respondent is summarised by 9 dimension scores (item means), which are
z-standardised and clustered with K-means.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 42
N_INIT = 25

# item numbers (P1..Pn) that belong to each dimension
MKT_DIMS = {
    "Trust": range(1, 6),
    "Commitment": range(6, 10),
    "Communication": range(10, 14),
    "Conflict handling": range(14, 17),
}
SQ_DIMS = {
    "Tangibles": range(1, 5),
    "Reliability": range(5, 10),
    "Responsiveness": range(10, 14),
    "Assurance": range(14, 18),
    "Empathy": range(18, 23),
}
SQ_LEVELS = {"Low": (22, 51), "Medium": (52, 80), "High": (81, 110)}


def load_survey(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two survey sheets/files and validate them."""
    if str(path).endswith(".csv"):
        df = pd.read_csv(path)
        mkt = df[[f"MKT_P{i}" for i in range(1, 17)]].rename(columns=lambda c: c.replace("MKT_", ""))
        sq = df[[f"SQ_P{i}" for i in range(1, 23)]].rename(columns=lambda c: c.replace("SQ_", ""))
    else:
        x = pd.ExcelFile(path)
        mkt = x.parse("MKT").drop(columns="ID", errors="ignore")
        sq = x.parse("CAL_SERV").drop(columns="ID", errors="ignore")
    assert mkt.shape[1] == 16 and sq.shape[1] == 22, "unexpected number of items"
    both = pd.concat([mkt.add_prefix("MKT_"), sq.add_prefix("SQ_")], axis=1)
    assert both.notna().all().all(), "missing values found"
    assert ((both.to_numpy() >= 1) & (both.to_numpy() <= 5)).all(), "values outside the 1-5 scale"
    return mkt.reset_index(drop=True), sq.reset_index(drop=True)


def dimension_scores(mkt: pd.DataFrame, sq: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for name, items in MKT_DIMS.items():
        out[name] = mkt[[f"P{i}" for i in items]].mean(axis=1)
    for name, items in SQ_DIMS.items():
        out[name] = sq[[f"P{i}" for i in items]].mean(axis=1)
    return pd.DataFrame(out)


def cronbach_alpha(items: pd.DataFrame) -> float:
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


def describe_dimensions(scores: pd.DataFrame) -> pd.DataFrame:
    q1, q3 = scores.quantile(.25), scores.quantile(.75)
    iqr = q3 - q1
    outliers = ((scores < q1 - 1.5 * iqr) | (scores > q3 + 1.5 * iqr)).sum()  # Tukey fences
    return pd.DataFrame({"mean": scores.mean(), "sd": scores.std(ddof=1),
                         "skewness": scores.apply(stats.skew, bias=False),
                         "kurtosis": scores.apply(stats.kurtosis, bias=False),
                         "tukey_outliers": outliers}).round(2)


def vif(scores: pd.DataFrame) -> pd.Series:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = np.column_stack([np.ones(len(scores)), scores.values])
    return pd.Series([variance_inflation_factor(X, i + 1) for i in range(scores.shape[1])],
                     index=scores.columns).round(2)


def standardise(scores: pd.DataFrame) -> np.ndarray:
    """z-scores computed once on the full data set."""
    return StandardScaler().fit_transform(scores)


def fit_kmeans(Z: np.ndarray, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z)


def evaluate_k(Z: np.ndarray, k_range=range(2, 9)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = fit_kmeans(Z, k)
        rows.append({"k": k, "WCSS": km.inertia_,
                     "silhouette": silhouette_score(Z, km.labels_),
                     "davies_bouldin": davies_bouldin_score(Z, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def bootstrap_stability(Z: np.ndarray, k: int, reference: np.ndarray, n_boot: int = 200,
                        seed: int = SEED) -> np.ndarray:
    """ARI between the reference partition and partitions from bootstrap re-fits.

    For each resample (drawn with replacement) K-means is re-fitted, every original
    observation is assigned to the nearest new centroid, and the resulting labels
    are compared with the reference labels via the Adjusted Rand Index.
    """
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=int(rng.integers(1e9))).fit(Z[idx])
        aris.append(adjusted_rand_score(reference, km.predict(Z)))
    return np.array(aris)


def compare_algorithms(Z: np.ndarray, k: int, reference: np.ndarray) -> pd.DataFrame:
    """Agreement of K-means with two alternative clustering algorithms."""
    gmm = GaussianMixture(k, covariance_type="full", n_init=10, random_state=SEED).fit(Z).predict(Z)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    rows = []
    for name, lab in [("K-means", reference), ("Gaussian mixture", gmm), ("Ward hierarchical", ward)]:
        rows.append({"algorithm": name, "silhouette": silhouette_score(Z, lab),
                     "ARI vs K-means": adjusted_rand_score(reference, lab)})
    return pd.DataFrame(rows)


def name_segments(scores: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Relabel clusters 0..k-1 ordered from highest to lowest mean perception."""
    order = scores.groupby(labels).mean().mean(axis=1).sort_values(ascending=False).index
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[l] for l in labels])


def segment_profiles(scores: pd.DataFrame, seg: np.ndarray) -> pd.DataFrame:
    g = scores.groupby(seg)
    return pd.concat({"mean": g.mean().T, "sd": g.std(ddof=1).T}, axis=1).round(2)


def contrast_two_segments(scores: pd.DataFrame, seg: np.ndarray) -> pd.DataFrame:
    """Descriptive comparison (difference of means and Cohen's d, pooled SD).

    No significance tests: the dimensions are the same variables used to build the
    clusters, so p-values would be circular.
    """
    a, b = scores[seg == 0], scores[seg == 1]
    diff = a.mean() - b.mean()
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    out = pd.DataFrame({"difference (S0 - S1)": diff, "cohen_d": diff / sp})
    out["rank"] = out["difference (S0 - S1)"].rank(ascending=False).astype(int)
    return out.round(2).sort_values("rank")


def service_quality_level(sq: pd.DataFrame) -> pd.Series:
    total = sq.sum(axis=1)
    return pd.cut(total, [21, 51, 80, 110], labels=list(SQ_LEVELS)).astype(str)
