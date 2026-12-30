# Customer Segmentation with K-means: Relational Marketing & Service Quality in a Transport Company

Unsupervised-learning project that segments **1,700 users of a passenger-transport service** according to how they perceive the company's **relational marketing** (16 items, 4 dimensions) and **service quality** (SERVQUAL, perception-only, 22 items, 5 dimensions). Python · pandas · scikit-learn · statsmodels · matplotlib.

> Originally developed as the research project of the course *Trabajo de Investigación* (B.Sc. in Statistical Engineering, Universidad Nacional de Trujillo, Peru, 2026). This repository re-packages the analysis as a reproducible data-science project. The original survey data are **private**; see [Data](#data).

![Segment profiles](results/figures/segment_radar.png)

## Key results

| | |
|---|---|
| Respondents | 1,700 (97.1 % of the 1,750 registered users) |
| Survey reliability (Cronbach's α) | 0.75 relational marketing · 0.86 service quality · 0.83 full survey |
| Chosen number of segments | **k = 2** (silhouette 0.19, highest among k = 2…8) |
| Segment sizes | **Satisfied** 966 (56.8 %) · **Critical** 734 (43.2 %) |
| Stability (200 bootstraps) | mean ARI = **0.92** (sd 0.05) |
| Largest gaps between segments | Tangibles (0.95), Assurance (0.85), Responsiveness (0.77), Empathy (0.74), Reliability (0.72) points on a 1–5 scale |
| Smallest gaps | Trust (0.13), Commitment (0.26), Communication (0.28) |

**Business reading.** The two groups differ mostly in how they judge the *physical service* (vehicles, safety, responsiveness, empathy, reliability) and much less in the *relationship* dimensions (trust, commitment, communication). All 71 users with a *Low* overall service-quality score fall in the Critical segment and all 396 with a *High* score in the Satisfied one. Improving the service experience is therefore a more promising lever for the Critical segment than communication campaigns.

### What the data do *not* show (limitations)

I report these on purpose; they are part of the result:

- **Weak cluster structure.** Mean silhouette is 0.19 for k = 2 (and lower for larger k), below the usual 0.25 threshold (Kaufman & Rousseeuw, 1990). The PCA map shows a continuum of perceptions rather than two separated islands. The segments are best read as a **reproducible partition of a continuum**, not as natural groups.
- **Algorithm dependence.** Gaussian-mixture and Ward partitions agree only moderately with K-means (ARI 0.52 and 0.41). The 2-segment split is stable *for K-means* but is not algorithm-independent.
- **No significance tests between segments.** The nine dimensions are the same variables used to build the clusters, so p-values would be circular. Differences are reported **descriptively** (difference of means, Cohen's *d*, ranking).
- **Cross-sectional, perception-only data from a single company**; results cannot be generalised without replication.

![Choosing k](results/figures/k_selection.png)

<p align="center">
<img src="results/figures/pca_segments.png" width="48%"> <img src="results/figures/bootstrap_ari.png" width="48%">
</p>

## Method

1. **Validation & scoring**: range and missing-value checks; dimension score = mean of its items; Cronbach's α; skewness/kurtosis; Tukey outliers (kept); VIF (no severe multicollinearity).
2. **Standardisation**: z-scores computed once on the full data set (K-means is distance based).
3. **Choosing k** (2…8): elbow (WCSS), mean silhouette, Davies–Bouldin, Calinski–Harabasz. `n_init = 25`, `random_state = 42`.
4. **Stability**: 200 bootstrap resamples; K-means refitted on each, all original observations assigned to the nearest new centroid, agreement with the reference partition measured with the **Adjusted Rand Index (ARI)** (Hubert & Arabie, 1985).
5. **Robustness**: comparison with Gaussian mixture models and Ward hierarchical clustering.
6. **Profiling**: segment means/SDs, radar chart, difference of means, Cohen's *d* (pooled SD, descriptive), PCA map.
7. **Link with overall service quality**: sum of the 22 service-quality items (22–110) cut into Low (22–51), Medium (52–80), High (81–110) and cross-tabulated with segment (row percentages).

## Repository structure

```
├── README.md
├── requirements.txt
├── data/
│   ├── synthetic_survey.csv        # 1,700 simulated respondents x 38 items (no real person)
│   ├── item_marginals.csv          # aggregate answer proportions per item
│   └── item_correlations.csv       # 38 x 38 item correlation matrix
├── src/
│   ├── segmentation.py             # pipeline functions
│   ├── plots.py                    # figures
│   ├── run_analysis.py             # end-to-end run -> tables & figures
│   ├── make_synthetic.py           # builds the synthetic data (Gaussian copula)
│   └── extract_item_summary.py     # owner-only: aggregates from the private data
├── notebooks/segmentation_walkthrough.ipynb   # step-by-step walkthrough (synthetic data)
└── results/                        # tables + figures from the original private data
```

## How to run

```bash
git clone <this-repo-url> && cd customer-segmentation-kmeans
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# full pipeline on the synthetic data
python src/run_analysis.py --data data/synthetic_survey.csv --out results_synthetic

# or open the walkthrough
jupyter notebook notebooks/segmentation_walkthrough.ipynb
```

## Data

The original survey was answered by customers of a private transport company, so **respondent-level data and the company's identity are not published**. To keep the project reproducible:

- `data/synthetic_survey.csv` is a **synthetic** data set generated with a Gaussian copula from aggregate statistics only (answer proportions per item and the item correlation matrix). It has the same structure as the real data, but every row is simulated.
- Running the pipeline on the synthetic data gives the same qualitative picture (k = 2 favoured, silhouette ≈ 0.19, stable partition, same ranking of dimensions) but **not identical numbers**. The headline results above and the files in `results/` come from the original data.

## Author

**Rodrigo Sebastián Gil Mosqueira**: Statistical Engineering student (Universidad Nacional de Trujillo, Peru). Contact: rodrigm200514@gmail.com

## References

- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*(1), 193–218.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding groups in data*. Wiley.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proc. 5th Berkeley Symposium*.
- Parasuraman, A., Zeithaml, V., & Berry, L. (1988). SERVQUAL. *Journal of Retailing, 64*(1), 12–40.
- Rousseeuw, P. J. (1987). Silhouettes. *Journal of Computational and Applied Mathematics, 20*, 53–65.
