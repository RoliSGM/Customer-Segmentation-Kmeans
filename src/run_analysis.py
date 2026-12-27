"""Run the full analysis and write tables/figures to results/.

Usage:
    python src/run_analysis.py --data data/synthetic_survey.csv --out results_synthetic
    python src/run_analysis.py --data path/to/private_survey.xlsx --out results
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import plots
import segmentation as sg

SEG_LABEL = {0: "Satisfied", 1: "Critical"}


def main(data, out, k=2, n_boot=200):
    os.makedirs(f"{out}/figures", exist_ok=True)
    mkt, sq = sg.load_survey(data)
    scores = sg.dimension_scores(mkt, sq)

    # 1. data quality & descriptives
    rel = {"relational_marketing_alpha": sg.cronbach_alpha(mkt), "service_quality_alpha": sg.cronbach_alpha(sq),
           "full_survey_alpha": sg.cronbach_alpha(pd.concat([mkt.add_prefix("m"), sq.add_prefix("s")], axis=1)), "n": len(scores)}
    desc = sg.describe_dimensions(scores); desc["VIF"] = sg.vif(scores)
    desc.to_csv(f"{out}/descriptives.csv")

    # 2. choose k
    Z = sg.standardise(scores)
    ev = sg.evaluate_k(Z); ev.round(3).to_csv(f"{out}/k_selection.csv", index=False)
    plots.k_selection(ev, f"{out}/figures/k_selection.png")

    # 3. final model + stability + algorithm comparison
    km = sg.fit_kmeans(Z, k)
    seg = sg.name_segments(scores, km.labels_)
    aris = sg.bootstrap_stability(Z, k, seg, n_boot=n_boot)
    plots.ari_hist(aris, f"{out}/figures/bootstrap_ari.png")
    algo = sg.compare_algorithms(Z, k, seg); algo.round(3).to_csv(f"{out}/algorithm_comparison.csv", index=False)

    # 4. profiles
    prof = sg.segment_profiles(scores, seg); prof.to_csv(f"{out}/segment_profiles.csv")
    sizes = {s: int((seg == s).sum()) for s in range(k)}
    plots.radar(prof, sizes, SEG_LABEL, f"{out}/figures/segment_radar.png")
    plots.pca_map(Z, seg, SEG_LABEL, f"{out}/figures/pca_segments.png")
    contrast = sg.contrast_two_segments(scores, seg); contrast.to_csv(f"{out}/segment_contrast.csv")
    plots.differences(contrast, f"{out}/figures/segment_differences.png")

    # 5. segment x service-quality level (descriptive contingency table)
    level = sg.service_quality_level(sq)
    ct = pd.crosstab(pd.Series(seg).map(SEG_LABEL), level).reindex(columns=["Low", "Medium", "High"], fill_value=0)
    ct["Total"] = ct.sum(axis=1); ct.to_csv(f"{out}/segment_vs_level_counts.csv")
    (ct.div(ct["Total"], axis=0) * 100).round(1).to_csv(f"{out}/segment_vs_level_row_pct.csv")

    summary = {**{k_: round(float(v), 3) for k_, v in rel.items()}, "k": k, "segment_sizes": sizes,
               "silhouette_k2": round(float(ev.loc[ev.k == k, "silhouette"].iloc[0]), 3),
               "bootstrap_ari_mean": round(float(aris.mean()), 3), "bootstrap_ari_sd": round(float(aris.std()), 3)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2)); print(ev.round(2).to_string(index=False)); print(ct); print(algo.round(2)); print(contrast)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--k", type=int, default=2); ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args(); main(a.data, a.out, a.k, a.n_boot)
