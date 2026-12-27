"""Generate a synthetic survey with the same structure as the private one.

Method: Gaussian copula. Each item keeps its observed marginal distribution
(proportion of answers 1..5) and the 38 items keep their pairwise correlations,
but every row is simulated, so no real respondent is reproduced.

    python src/make_synthetic.py --n 1700 --seed 7 --out data/synthetic_survey.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1700); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="data/synthetic_survey.csv")
a = ap.parse_args()

marg = pd.read_csv("data/item_marginals.csv", index_col="item")
corr = pd.read_csv("data/item_correlations.csv", index_col=0).loc[marg.index, marg.index]

# make the correlation matrix positive definite, then simulate latent normals
w, v = np.linalg.eigh(corr.values); w = np.clip(w, 1e-6, None)
S = v @ np.diag(w) @ v.T; d = np.sqrt(np.diag(S)); S = S / np.outer(d, d)
rng = np.random.default_rng(a.seed)
L = rng.multivariate_normal(np.zeros(len(S)), S, size=a.n)

out = {}
for j, item in enumerate(marg.index):
    cuts = norm.ppf(np.clip(marg.loc[item].cumsum().values[:-1], 1e-6, 1 - 1e-6))
    out[item] = np.searchsorted(cuts, L[:, j]) + 1
pd.DataFrame(out).to_csv(a.out, index=False)
print(f"wrote {a.out}: {a.n} synthetic respondents x {len(out)} items")
