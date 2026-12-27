"""Figures for the segmentation project."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

C = {"S0": "#2a6f97", "S1": "#d1495b", "grid": "#d9d9d9", "text": "#333333"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "figure.dpi": 130})


def k_selection(ev: pd.DataFrame, path: str):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].plot(ev.k, ev.WCSS, "o-", color=C["S0"]); ax[0].set_title("Elbow: WCSS")
    ax[1].plot(ev.k, ev.silhouette, "o-", color=C["S1"]); ax[1].axhline(.25, ls="--", color="#777")
    ax[1].text(ev.k.max(), .232, "0.25 threshold", ha="right", fontsize=8, color="#555")
    ax[1].set_title("Mean silhouette")
    ax[2].plot(ev.k, ev.davies_bouldin, "o-", color="#6a994e"); ax[2].set_title("Davies-Bouldin (lower = better)")
    for a in ax: a.set_xlabel("k (number of clusters)"); a.grid(color=C["grid"], lw=.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def radar(prof: pd.DataFrame, sizes: dict, labels: dict, path: str):
    dims = list(prof.index); ang = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.4, 6.2), subplot_kw={"polar": True})
    for s, col in zip(sorted(sizes), (C["S0"], C["S1"])):
        v = prof[("mean", s)].tolist(); v += v[:1]
        ax.plot(ang, v, color=col, lw=2, label=f"{labels[s]} (n = {sizes[s]})"); ax.fill(ang, v, color=col, alpha=.12)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(dims, fontsize=8.5); ax.set_ylim(2, 4)
    ax.set_title("Mean dimension score by segment (1-5 scale)", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), frameon=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def pca_map(Z, seg, labels, path):
    p = PCA(2, random_state=42).fit(Z); X = p.transform(Z)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for s, col in zip(np.unique(seg), (C["S0"], C["S1"])):
        ax.scatter(*X[seg == s].T, s=9, alpha=.45, color=col, label=labels[s])
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]:.0%})")
    ax.set_title("Segments in PCA space: a continuum, not two islands")
    ax.legend(frameon=False, markerscale=2); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def ari_hist(aris, path):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.hist(aris, bins=25, color=C["S0"], alpha=.85)
    ax.axvline(aris.mean(), color=C["S1"], lw=2, label=f"mean ARI = {aris.mean():.2f}")
    ax.set_xlabel("Adjusted Rand Index vs. reference partition"); ax.set_ylabel("Bootstrap resamples")
    ax.set_title("Stability of the 2-segment solution (200 bootstraps)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def differences(contrast, path):
    c = contrast.sort_values("difference (S0 - S1)")
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.barh(c.index, c["difference (S0 - S1)"], color=C["S0"])
    for y, v in enumerate(c["difference (S0 - S1)"]): ax.text(v + .01, y, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_xlabel("Difference in mean score (Satisfied - Critical)"); ax.set_title("Where the segments differ most")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
