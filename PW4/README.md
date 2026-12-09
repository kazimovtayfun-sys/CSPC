# PW4 — Supervised and unsupervised machine learning

Session A predicts concrete strength, classifies the 40 MPa grade, and compares feature importance across models. Session B examines wine chemistry with PCA and K-Means before comparing the clusters with the recorded cultivars.

## Reproduce the analysis

Run these commands from `PW4/` with the course environment active and Python 3.11 installed.

```bash
python -m pip install -r requirements.txt
snakemake --cores 1
```

The command regenerates missing or stale outputs in [`results/`](results/). Session A reads the included [`data/concrete.csv`](data/concrete.csv). If that file is missing, the fetch rule downloads the public UCI data and adapts the column names. The wine measurements are supplied by scikit-learn.

## Session A — Concrete strength

### A1–A3. Data, cleaning and holdout

Yeh’s UCI Concrete Compressive Strength dataset contains 1,030 laboratory tests of concrete mixtures. The seven ingredient amounts and curing age are predictors, and measured compressive strength is the target. [Yeh (1998), UCI Machine Learning Repository](https://doi.org/10.24432/C5PK67)

| Column | Variable | Unit |
| --- | --- | --- |
| `cement` | Cement | kg/m³ |
| `slag` | Blast furnace slag | kg/m³ |
| `ash` | Fly ash | kg/m³ |
| `water` | Water | kg/m³ |
| `superplastic` | Superplasticizer | kg/m³ |
| `coarse_agg` | Coarse aggregate | kg/m³ |
| `fine_agg` | Fine aggregate | kg/m³ |
| `age` | Curing age | days |
| `strength` | Compressive strength | MPa |

All nine columns had zero missing values. Removing 25 exact duplicate records left 1,005 rows. A duplicate copied across the train/test boundary lets the model see the test case during training and can inflate its score. Measurements with the same recipe at different ages are still present, so this random row split evaluates held-out measurements and may include recipes already encountered during training. Both aggregates are typically in the high hundreds of kg/m³. Cement has the largest numerical range (438 kg/m³) and standard deviation (104.34 kg/m³), while superplasticizer has a range of 32.2 kg/m³ and a standard deviation of 5.92 kg/m³. [Descriptive statistics](results/A_describe.csv)

Cement and strength have an upward association (Pearson `r = 0.488`), with substantial spread at each cement level. The age plot shows a rise at early ages followed by a shallower and noisier relationship. The vertical bands correspond to common test ages. [Cleaning and split details](results/A_summary.txt)

![Concrete strength versus cement content and curing age](results/A_scatter.png)

The regression split was 80:20 with shuffling and seed 42, giving 804 training and 201 test rows. The separate classification split used the same fraction and seed and stratified on the 40 MPa label. Class 1 accounts for 35.82% in each partition. The strength column is excluded from the input features. Model selection uses five shuffled folds of the training set, seeded with 42 and stratified for classification. Each pipeline fits its transforms within its training fold. The holdout results show performance on rows outside the training set.

### A4. Linear regression

Ordinary least squares minimizes the squared residuals on the training set with an intercept. The fitted equation is below. The intercept is in MPa, the seven ingredient coefficients are in MPa per kg/m³, and the age coefficient is in MPa/day. [Full-precision coefficients](results/A_linear_coefficients.csv)

```text
strength (MPa) = -23.38935 + 0.11667 cement + 0.09807 slag + 0.08458 ash
                 - 0.13139 water + 0.33148 superplastic + 0.01552 coarse_agg
                 + 0.02065 fine_agg + 0.11064 age
```

| Train RMSE (MPa) | Test RMSE (MPa) | Test MAE (MPa) | Train R² | Train adjusted R² | Test R² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10.002 | 11.191 | 8.895 | 0.610 | 0.606 | 0.580 |

RMSE gives large errors extra weight, MAE gives the typical absolute error in MPa, and R² compares squared error with the error from a constant mean. Training adjusted R² is `1 − (1 − R²)(n − 1)/(n − p − 1)` for `n` training rows and `p` predictors. [Linear model metrics](results/A_linear_metrics.csv)

The residual is measured strength minus predicted strength. Mean residual is −10.41 MPa through day 7, +4.57 MPa from over 7 through 28 days, and +9.20 MPa from over 28 through 90 days. At 365 days the plotted residuals are negative again. The model overpredicts young concrete and underpredicts much of the middle range. The pattern suggests that a constant MPa-per-day slope misses the changing rate of strength gain. [Age-band summary](results/A_summary.txt)

![Test residuals of the linear model against curing age on a logarithmic axis](results/A_residuals.png)

### A5. Polynomial regression

Every degree includes powers and cross-products up to that total degree and leaves the constant term to the regression intercept. Standardization after expansion puts terms such as `coarse_agg³` and `superplastic` on comparable numerical scales. RMSE and training adjusted R² use the same definitions as above, with `p` equal to the number of expanded columns. [Polynomial metrics and design ranks](results/A_polynomial.csv)

| Degree | Features | Train RMSE (MPa) | Test RMSE (MPa) | Train R² | Train adjusted R² | Test R² | Train CV RMSE (MPa) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 10.002 | 11.191 | 0.610 | 0.606 | 0.580 | 10.202 |
| 2 | 44 | 6.989 | 8.308 | 0.809 | 0.798 | 0.769 | 7.599 |
| 3 | 164 | 4.396 | 5.952 | 0.925 | 0.905 | 0.881 | 7.051 |
| 4 | 494 | 2.334 | 39.410 | 0.979 | 0.945 | −4.206 | 49.061 |

Degree **3** minimizes mean cross-validation RMSE. Degree 4 uses 494 terms with only 804 training rows, and the expanded training matrix has numerical rank 414. Redundant and nearly redundant terms make a flexible fit unstable on new rows. Degree 4 lowers train error while increasing test error by over six times relative to degree 3. Adjusted R² still rises from 0.905 to 0.945 because the improvement in training fit outweighs its fixed complexity penalty.

### A6. KNN and the entropy tree

KNN uses uniform votes from its `K` nearest observations with Euclidean distance (`p = 2`). Standardization is used inside the pipeline so the distance does not mainly reflect variables with large numerical units. `K = 1` had the highest training CV accuracy, and the holdout sweep shows the variance of individual comparisons. At `K = 1`, accuracy is 83.08% with scaling and 83.58% without it, a one-row difference on this split. [K sweep](results/A_knn_sweep.csv) · [Scaled versus raw](results/A_knn_scaling.csv)

| K | Train accuracy | Test accuracy | Train CV accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 99.75% | 83.08% | 87.44% |
| 3 | 93.41% | 80.10% | 85.32% |
| 5 | 90.67% | 81.59% | 84.08% |
| 7 | 89.30% | 83.58% | 83.33% |
| 15 | 84.83% | 82.59% | 81.59% |
| 25 | 84.08% | 80.60% | 80.97% |
| 51 | 80.47% | 78.11% | 78.61% |
| 101 | 75.75% | 73.63% | 74.38% |

![Train and test accuracies of scaled KNN by number of neighbors](results/A_knn_sweep.png)

| Split seed | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected KNN test accuracy | 84.08% | 84.08% | 87.56% | 85.57% | 85.07% |

The five scores have a mean of 85.27%, sample standard deviation of 1.43 percentage points, and range of 3.48 points. Differences of 0.50 points between scaled and raw at `K = 1`, and between scaled `K = 1` and `K = 7`, are small relative to that split-to-split spread. The 9.45-point drop from `K = 1` to `K = 101` is much larger and fits the loss of local detail as `K` grows. [Split sensitivity](results/A_knn_splits.csv)

The tree chooses unscaled feature thresholds that maximize entropy reduction. `min_samples_leaf=1` permits the full range of growth in the depth sweep. Seed 0 fixes choices among equivalent splits. [Tree sweep](results/A_tree_sweep.csv)

| Maximum depth | Leaves | Train accuracy | Test accuracy | Train CV accuracy |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2 | 75.50% | 70.15% | 75.50% |
| 2 | 4 | 75.50% | 70.15% | 75.50% |
| 3 | 8 | 83.96% | 79.60% | 82.84% |
| 4 | 16 | 86.94% | 82.59% | 83.95% |
| 5 | 26 | 88.93% | 84.58% | 84.70% |
| 6 | 38 | 93.03% | 84.08% | 86.20% |
| **8** | **61** | **97.26%** | **85.57%** | **87.31%** |
| Unlimited (actual depth 11) | 80 | 99.75% | 88.06% | 88.43% |

The train–test gap is about 4–5 points through depth 5 and about 12 points at depth 8 and without a limit. Depth **8** is the shallowest candidate within one training CV standard error of the highest scoring tree (88.43% with a 1.37-point standard error). The cap removes 19 leaves and shortens the longest explanation by three questions. On this holdout, it costs five correct decisions (2.49 percentage points) relative to the unlimited tree.

The root asks whether **age ≤ 42 days**. Curing age is physically relevant because strength increases as hydration proceeds. Below the root the tree splits the younger branch at 257.70 kg/m³ of cement and the older branch at 6.45 kg/m³ of superplasticizer. The 42-day boundary is a split learned from this sample. [Top two levels](results/A_tree_top.txt)

![Train and test accuracies of the entropy tree by depth limit](results/A_tree_sweep.png)

### A7. Classification metrics and threshold

| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN, K = 1 | 55 | 17 | 17 | 112 | 0.831 | 0.764 | 0.764 | 0.764 |
| Tree, maximum depth 8 | 62 | 19 | 10 | 110 | 0.856 | 0.765 | 0.861 | 0.810 |

A false positive accepts a mix whose measured strength is below 40 MPa. Precision measures how many accepted mixes truly meet the specification, so `1 − precision` is the false acceptance share among accepted mixes. The false-positive rate `FP / (FP + TN)` measures the fraction of weaker mixes accepted. Recall measures how many qualifying mixes the model accepts. F1 balances precision and recall by their harmonic mean. [Default prediction metrics](results/A_metrics.csv)

The threshold sweep uses the tree’s positive fraction in the reached leaf. For the table, predictions are positive at `p ≥ threshold`. The tree’s default `predict` assigns exact probability ties at 0.5 to class 0, which accounts for the difference at 0.5 between the two tables. [Threshold sweep](results/A_thresholds.csv)

| Tree threshold | TN | FP | FN | TP | Test precision | Test recall | Training OOF cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 105 | 24 | 10 | 62 | 0.721 | 0.861 | 217 |
| 0.5 | 107 | 22 | 10 | 62 | 0.738 | 0.861 | 209 |
| **0.7** | **110** | **19** | **10** | **62** | **0.765** | **0.861** | **179** |
| 0.9 | 115 | 14 | 18 | 54 | 0.794 | 0.750 | 182 |

**0.7** minimizes `3 × FP + FN` on out-of-fold (OOF) predictions from the training set. The 3:1 cost is an illustrative preference for avoiding false acceptances. Moving from 0.7 to 0.9 removes five more false positives on the holdout but rejects eight more qualifying mixes and reduces recall by 11.1 percentage points.

### A8. Feature importance

The standardized slopes show MPa per one training standard deviation of a predictor. Tree importance is the predictor’s normalized, sample-weighted entropy decrease. Permutation importance is the mean and standard deviation of the drop in held-out F1 over 20 independent shuffles of the feature (seed 0). [Full-precision importance table](results/A_importance.csv)

| Feature | Raw slope | Standardized slope | Tree entropy share | KNN F1 drop ± SD | Tree F1 drop ± SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cement | 0.1167 | 12.119 | 0.275 | 0.132 ± 0.036 | 0.188 ± 0.032 |
| Slag | 0.0981 | 8.437 | 0.055 | 0.058 ± 0.026 | 0.008 ± 0.011 |
| Ash | 0.0846 | 5.440 | 0.044 | 0.045 ± 0.024 | 0.004 ± 0.017 |
| Water | −0.1314 | −2.828 | 0.081 | 0.064 ± 0.023 | 0.044 ± 0.011 |
| Superplasticizer | 0.3315 | 1.971 | 0.158 | 0.063 ± 0.023 | 0.173 ± 0.027 |
| Coarse aggregate | 0.0155 | 1.199 | 0.018 | 0.004 ± 0.021 | 0.007 ± 0.004 |
| Fine aggregate | 0.0206 | 1.670 | 0.102 | 0.052 ± 0.033 | 0.070 ± 0.018 |
| Age | 0.1106 | 6.895 | 0.268 | 0.112 ± 0.019 | 0.177 ± 0.034 |

The three largest absolute raw slopes are for superplasticizer, water and cement. After accounting for a typical training-set change of each input, the ranking is cement, slag and age. The classification importance measures rank cement and age first and second. Superplasticizer is third for both tree measures, and water is marginally third for KNN with overlapping shuffle spreads. Cement’s positive slope, water’s negative slope and the importance of age are consistent with the water-to-cement ratio and curing time affecting strength. The base models use separate ingredient inputs, so their rankings do not directly isolate a ratio. Correlated or substitutable ingredients can share predictive information, and the fitted model’s reliance on a feature does not establish the effect of intervening on it.

![Standardized coefficients, tree entropy importance and KNN permutation importance](results/A_importance.png)

### Bonus. Physics-based features

| Linear specification | Features | Test R² |
| --- | ---: | ---: |
| Original inputs | 8 | 0.580 |
| Replace age with `log(age)` | 8 | 0.804 |
| Also replace water with `water / (cement + slag + ash)` | 8 | 0.806 |

Both eight-feature fits beat the degree-2 expansion (44 features, test R² 0.769). Taking the logarithm captures rapid early strength gain followed by a slowdown and accounts for most of the gain from the two transformations. The degree-3 fit reaches 0.881 with 164 features. Mechanism-based features capture useful curvature with the original number of inputs, while extra interactions can improve fit further on this split. [Physics model metrics](results/A_physics_bonus.csv)

## Session B — Wine chemistry

### B1. Measurements

The UCI Wine dataset contains 178 wines from one region of Italy and 13 measurements covering alcohol, malic acid, ash and its alkalinity, magnesium, phenols, proanthocyanins, colour intensity, hue, the OD280/OD315 ratio of diluted wines, and proline. `load_wine(as_frame=True)` supplies the measurements locally through scikit-learn. PCA and K-Means use only those 13 measurements. [Aeberhard and Forina (1992), Wine, UCI Machine Learning Repository](https://doi.org/10.24432/C5PC7J).

Proline has the largest numerical range and sample standard deviation (1,402 and 314.91), followed by magnesium (92 and 14.28) and ash alkalinity (19.40 and 3.34). Nonflavonoid phenols (0.53 and 0.124), hue (1.23 and 0.229), and ash (1.87 and 0.274) have the three smallest values of both. These spreads are measured on each column's original scale. [Full descriptive statistics](results/B_feature_summary.csv).

### B2. PCA in the original units

Raw PC1 explains **99.81%** of the variance. PCA centres each measurement but leaves its numerical spread intact, so proline's much larger spread produces a loading close to 1. The component mainly describes proline in the recorded units, and converting units could change the apparent balance between measurements. It is a poor summary of the wine chemistry as a whole.

| Measurement | Raw PC1 loading |
| --- | ---: |
| Proline | +0.999823 |
| Magnesium | +0.017868 |
| Ash alkalinity | −0.004671 |
| Colour intensity | +0.002327 |
| Alcohol | +0.001659 |
| Flavonoids | +0.001567 |
| Total phenols | +0.000990 |
| OD280/OD315 | +0.000705 |
| Malic acid | −0.000681 |
| Proanthocyanins | +0.000601 |
| Ash | +0.000195 |
| Hue | +0.000171 |
| Nonflavonoid phenols | −0.000123 |

### B3. PCA after standardisation

`StandardScaler` subtracts each measurement's mean and divides by its population standard deviation. The resulting column means are within `8 × 10⁻¹⁵` of 0 and all population standard deviations round to 1. Keeping all 13 components in PCA makes their variance contributions comparable. The first two keep **55.41%** together. Eight are needed to reach 90%, because the cumulative share goes from 89.34% at seven to 92.02% at eight.

| Component | Explained variance (%) | Cumulative (%) |
| ---: | ---: | ---: |
| 1 | 36.20 | 36.20 |
| 2 | 19.21 | 55.41 |
| 3 | 11.12 | 66.53 |
| 4 | 7.07 | 73.60 |
| 5 | 6.56 | 80.16 |
| 6 | 4.94 | 85.10 |
| 7 | 4.24 | 89.34 |
| 8 | 2.68 | 92.02 |
| 9 | 2.22 | 94.24 |
| 10 | 1.93 | 96.17 |
| 11 | 1.74 | 97.91 |
| 12 | 1.30 | 99.20 |
| 13 | 0.80 | 100.00 |

![Individual and cumulative explained variance after standardisation](results/B_scree.png)

Each component's loadings are sorted by absolute magnitude. With the signs shown, flavonoids, total phenols, OD280/OD315 and proanthocyanins push PC1 up, while nonflavonoid phenols, malic acid and ash alkalinity push it down. Colour intensity, alcohol, proline, ash and magnesium push PC2 up, while hue and OD280/OD315 push it down. Reversing the sign of a whole component would reverse its axis and preserve the relationships between the samples.

| PC1 measurement | Loading | PC2 measurement | Loading |
| --- | ---: | --- | ---: |
| Flavonoids | +0.4229 | Colour intensity | +0.5300 |
| Total phenols | +0.3947 | Alcohol | +0.4837 |
| OD280/OD315 | +0.3762 | Proline | +0.3649 |
| Proanthocyanins | +0.3134 | Ash | +0.3161 |
| Nonflavonoid phenols | −0.2985 | Magnesium | +0.2996 |
| Hue | +0.2967 | Hue | −0.2792 |
| Proline | +0.2868 | Malic acid | +0.2249 |
| Malic acid | −0.2452 | OD280/OD315 | −0.1645 |
| Ash alkalinity | −0.2393 | Total phenols | +0.0650 |
| Alcohol | +0.1443 | Proanthocyanins | +0.0393 |
| Magnesium | +0.1420 | Nonflavonoid phenols | +0.0288 |
| Colour intensity | −0.0886 | Ash alkalinity | −0.0106 |
| Ash | −0.0021 | Flavonoids | −0.0034 |

The scatter suggests three broad groups at the upper left, lower centre and right, with points near the boundaries.

![Unlabelled scores for all 178 wines on PC1 and PC2](results/B_pca_unlabeled.png)

### B4. K-Means initialisation and the elbow

K-Means minimises inertia, the sum of squared distances from samples to their assigned centres. `k-means++` spreads the starting centres out and `max_iter=300` limits the number of updates per fit. Each seed reproduces its starting sequence. Different single starts at `k=3` can converge to different local minima, as the inertia values show. With `n_init=10`, the lowest-inertia solution among ten runs is kept, reducing sensitivity to the initial centres.

| Seed (`n_init=1`) | Inertia |
| ---: | ---: |
| 0 | 1277.93 |
| 1 | 1278.76 |
| 2 | 1277.93 |
| 3 | 1277.93 |
| 4 | 1279.97 |
| 5 | 1278.76 |
| 6 | 1282.46 |
| 7 | 1278.76 |

The elbow sweep uses ten starts with seed 0 at every `k`. Inertia drops by about 655 from one to two centres, by 381 from two to three, and by only 97 from three to four, with smaller gains thereafter. The bend is at **`k=3`**. Increasing `k` can always match or improve the best achievable inertia, and a cluster per wine would drive inertia to zero. The elbow weighs improvement against the added clusters. [Elbow values for k = 1–10](results/B_elbow.csv)

![Inertia by cluster count for the scaled wine data](results/B_elbow.png)

### B5. Cluster sizes and chemistry

The centroids were transformed back to the original scales with `scaler.inverse_transform`. Cluster IDs are the IDs assigned by the fitted model.

| Measurement | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | ---: | ---: | ---: |
| Number of wines | 65 | 51 | 62 |
| Alcohol | 12.251 | 13.134 | 13.677 |
| Malic acid | 1.897 | 3.307 | 1.998 |
| Ash | 2.231 | 2.418 | 2.466 |
| Ash alkalinity | 20.063 | 21.241 | 17.463 |
| Magnesium | 92.738 | 98.667 | 107.968 |
| Total phenols | 2.248 | 1.684 | 2.848 |
| Flavonoids | 2.050 | 0.819 | 3.003 |
| Nonflavonoid phenols | 0.358 | 0.452 | 0.292 |
| Proanthocyanins | 1.624 | 1.146 | 1.922 |
| Colour intensity | 2.973 | 7.235 | 5.454 |
| Hue | 1.063 | 0.692 | 1.065 |
| OD280/OD315 | 2.803 | 1.697 | 3.163 |
| Proline | 510.169 | 619.059 | 1100.226 |

- Cluster 0 has the lightest colour intensity and the lowest alcohol and proline, with intermediate phenol levels.
- Cluster 1 has the strongest colour intensity and most malic acid, with low hue, flavonoids and OD280/OD315.
- Cluster 2 has the highest proline, alcohol, total phenols and flavonoids and the lowest ash alkalinity.

![Clusters fitted on all 13 scaled measurements and projected onto the two-PC plane](results/B_pca_clusters.png)

### B6. Agreement with the cultivars

Agreement sums the number of wines in each cluster's most common cultivar and divides the total by 178. This makes agreement independent of how the clustering algorithm numbers the clusters. The same K-Means settings (`k=3`, ten starts and seed 0) were used for all three representations.

| K-Means inputs | Majority matches | Agreement |
| --- | ---: | ---: |
| All 13 scaled measurements | 172 / 178 | 96.63% |
| All 13 raw measurements | 125 / 178 | 70.22% |
| PC1 and PC2 of the scaled measurements | 172 / 178 | 96.63% |

| K-Means inputs | True cultivar | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | ---: | ---: | ---: | ---: |
| All scaled measurements | 0 | 0 | 0 | 59 |
| All scaled measurements | 1 | 65 | 3 | 3 |
| All scaled measurements | 2 | 0 | 48 | 0 |
| All raw measurements | 0 | 0 | 46 | 13 |
| All raw measurements | 1 | 50 | 1 | 20 |
| All raw measurements | 2 | 19 | 0 | 29 |
| Scaled PC1 and PC2 | 0 | 0 | 59 | 0 |
| Scaled PC1 and PC2 | 1 | 65 | 5 | 1 |
| Scaled PC1 and PC2 | 2 | 0 | 0 | 48 |

In raw units, proline dominates Euclidean distances, just as it dominates raw PC1. That representation mixes the cultivars much more heavily. Scaling lets several chemical measurements contribute to the distances. The first two scaled PCs capture much of the separation even though they explain only 55.41% of the variance. They give the same total agreement here, with a different distribution of the six cultivar-1 wines across the other clusters. The high agreement shows that the three cultivars had distinct multivariate chemical profiles in this sample, with some overlap.

### B7–B8. Workflow and submission

The [`Snakefile`](Snakefile) declares four rules. `fetch` runs `fetch_concrete.py` to generate `data/concrete.csv`. `session_a` uses that file and `sessionA.py` to generate the Session A results, including `results/A_metrics.csv`. `session_b` uses `sessionB.py` to generate the Session B results, including `results/B_agreement.csv`. `all` requests the tables and figures from both analyses.

| Check | Observed result |
| --- | --- |
| `snakemake -n` with `data/` and `results/` absent | Scheduled `fetch`, `session_a`, `session_b`, and `all`. Session A depended on the concrete CSV, while Session B could run independently. |
| `snakemake --cores 1` in that clean directory | Downloaded the 1,030-row UCI dataset and regenerated the concrete and wine results. All four jobs completed. |
| Same command again | Reported `Nothing to be done (all requested files are present and up to date).` The required outputs existed and their declared inputs had not changed. |
| Edited tree `min_samples_leaf` from 1 to 2 | Ran `session_a` and `all`. The concrete CSV and all Session B outputs had identical checksums. `fetch` depends on its own script, and both its script and CSV were already up to date. The Session B rule depends on its separate script. |
| Removed the scree figure in the verification copy | Ran `session_b` and `all` and regenerated an identical figure. |

The submitted version uses `min_samples_leaf=1`. The data, Python scripts, figures, and full-precision result tables are included alongside this report.

### Bonus. What labels buy you

The stratified 75/25 split with seed 42 gives 133 training wines and 45 test wines. Each KNN uses five neighbours and its pipeline fits scaling, and PCA where applicable, on the training measurements. Both pipelines correctly classify **42 of 45 test wines (93.33%)**. The cluster agreement of 96.63% comes from fitting on all 178 wines and then naming clusters by their majority cultivars on those same wines. The supervised figures score predetermined cultivar predictions on held-out wines, so the percentages answer different questions. [Supervised scores](results/B_bonus.csv).
