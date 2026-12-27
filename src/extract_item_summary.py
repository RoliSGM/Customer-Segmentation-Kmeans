"""OWNER-ONLY helper: derive aggregate item statistics from the private survey.

Writes data/item_marginals.csv (response proportions per item) and
data/item_correlations.csv (38 x 38 correlation matrix). No respondent-level
information is kept; these two files are what `make_synthetic.py` needs.
"""
import sys

import numpy as np
import pandas as pd

import segmentation as sg

mkt, sq = sg.load_survey(sys.argv[1])
X = pd.concat([mkt.add_prefix("MKT_"), sq.add_prefix("SQ_")], axis=1)
marg = pd.DataFrame({c: X[c].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) for c in X}).T
marg.columns = [f"p{i}" for i in range(1, 6)]
marg.round(4).to_csv("data/item_marginals.csv", index_label="item")
X.corr().round(3).to_csv("data/item_correlations.csv")
