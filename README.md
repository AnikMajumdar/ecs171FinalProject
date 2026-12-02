# Does Naive Bayes Still Win Early?
### Revisiting the Generative–Discriminative Trade-off on High-Dimensional Text

ECS 171 (Machine Learning), UC Davis, Fall 2026
Team: Sahana Narayan (team leader), Anik Majumdar, Wenjia Tan

Ng & Jordan (2002) showed that naive Bayes (generative) approaches its asymptotic error after
O(log p) training examples, while logistic regression (discriminative) needs O(p) examples but reaches
a lower asymptotic error. So naive Bayes should win with little data and logistic regression should win with more.
Their experiments used small, low-dimensional UCI datasets. **We test the claim on high-dimensional text**
(20 Newsgroups, p = 9,623 for hockey vs. space and 4,757 for IBM PC vs. Mac hardware) using the modern versions of both models:
multinomial naive Bayes on word counts and L2-regularized logistic regression on TF-IDF, with a linear SVM
as a third comparison model.

## Repository layout

```
├── notebooks/
│   ├── 01_eda_20newsgroups.ipynb  # exploratory data analysis: class balance, length, vocabulary, pair overlap, word dependence
│   ├── train_and_export.ipynb     # tuning, learning curves, crossover m*, model export
│   └── ablations.ipynb            # RQ4 representation/regularization and RQ3 vocabulary-size ablations
├── src/
│   ├── nbvslr.py                  # shared code: data loading, features, models, CV, learning curves, inference, ablations
│   └── predict.py                 # command-line inference with the exported models
├── app/
│   ├── app.py                     # Flask web app for the live demo
│   └── templates/index.html       # demo page (input → model → output)
├── models/                        # demo_bundle.joblib + results.json (created by the notebook); ablations.json, vocab_rq3.json (ablations notebook)
├── figures/                       # learning_curves.png, learning_curves_fixed_hp.png (created by the notebook); ablation_rq4.png, vocab_rq3.png (ablations notebook); eda_*.png (EDA notebook)
├── public/static/style.css        # the same stylesheet, served from Vercel's CDN (app/app.py reads it from here)
├── requirements.txt               # runtime dependencies (read by Vercel)
├── requirements-dev.txt           # adds Jupyter and matplotlib for the notebooks
├── .python-version                # Python 3.12 for Vercel
└── .vercelignore
```

## Setup

```bash
git clone https://github.com/AnikMajumdar/ecs171FinalProject.git
cd ecs171FinalProject
python3 -m venv .venv              # Windows: python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt                   # demo app only
pip install -r requirements.txt -r requirements-dev.txt   # also needed to run the notebooks (adds Jupyter, matplotlib)
```

Requires Python 3.9–3.12 (the pinned numpy/scipy have no Python 3.13 builds). Tested with Python 3.9.6. The package versions are pinned so the trained models in `models/` load exactly as saved.

## Reproduce the results

0. Explore the data (not needed for the steps below): open `notebooks/01_eda_20newsgroups.ipynb` in Jupyter or VS Code
   with the `.venv` kernel (see step 1) and run all cells (well under a minute). It covers class balance, document
   length, vocabulary and Zipf's law, the vocabulary overlap of the two tasks, and within-class word correlation, each
   with a short interpretation, and saves `figures/eda_*.png`.
1. Open `notebooks/train_and_export.ipynb` in Jupyter (`jupyter notebook`) or VS Code, select the `.venv`
   interpreter as the kernel, and run all cells (about 1–3 minutes).
   The first run downloads 20 Newsgroups (~14 MB) through scikit-learn.
2. The notebook writes:
   * `models/demo_bundle.joblib`: the trained models for every task and training size
   * `models/results.json`: per-seed errors, chosen hyperparameters, learning curves, win counts,
     Wilcoxon p-values and crossover points, for both the tuned and the fixed-hyperparameter setting
   * `figures/learning_curves.png` (hyperparameters tuned per subsample) and
     `figures/learning_curves_fixed_hp.png` (fixed hyperparameters)

The trained models are committed, so you can skip the notebook and go straight to the demo.

## Run the live demo

```bash
python app/app.py
```
Then open **http://127.0.0.1:5001**.

The page lets you:
1. Pick a task: **easy** (rec.sport.hockey vs. sci.space) or **hard** (comp.sys.ibm.pc.hardware vs. comp.sys.mac.hardware).
2. Pick the training size *m*: the models were trained on that many labeled documents.
3. Type a post or load a random held-out test post (its true label is shown).
4. See predictions from naive Bayes and logistic regression side by side: class probabilities,
   the words that pushed each model toward each class, and the linear SVM's prediction.
5. See where the current *m* sits on the learning curve, and score the selected models on the **entire
   held-out test set live**.

## Command-line inference

```bash
python src/predict.py "The goalie made 40 saves in overtime"
python src/predict.py --pair hard --m 32 "My Powerbook won't boot after adding RAM"
python src/predict.py --pair easy --evaluate
```

## Method summary

* **Data:** official date-based 20 Newsgroups split (`fetch_20newsgroups`), headers, footers and quoted
  replies removed, empty training documents dropped. The test set is only used for scoring.
* **Features:** lowercase, English stop words removed, `min_df = 2`. Bag-of-words counts for multinomial NB,
  TF-IDF for logistic regression and the SVM. The vocabulary is built from the unlabeled training text,
  so p stays fixed while *m* varies.
* **Tuning:** for every (*m*, seed) subsample, stratified CV on that subsample alone
  (`n_splits = min(5, smallest class count)`) picks NB α ∈ {0.01, 0.03, 0.1, 0.3, 1},
  LR C ∈ {0.1, 1, 10, 100} and SVM C ∈ {0.01, 0.1, 1, 10}. The test set is never used for tuning.
  As a robustness check, the curves are repeated with fixed α = 1, C_LR = 10, C_SVM = 1
  (the settings from our mid-quarter report).
* **Learning curves:** *m* ∈ {8, 16, 32, 64, 128, 256, 512, all}, 10 stratified subsamples per *m*
  (a single run at *m* = all; all models get the same subsamples), mean ± standard error of the test error
  and macro-F1. NB and LR are compared as pairs: the number of seeds where LR's error is lower and a
  Wilcoxon signed-rank p-value per *m*.
* **Crossover m\*:** the training size where the mean error curves cross: the smallest *m* from which LR's
  mean error is below NB's at every larger *m* ("no crossover" if LR never overtakes NB or is already ahead at
  the smallest *m*). It describes the mean curves only and is not a significance threshold. We also report the
  first *m* where LR's mean error is lower and the first *m* with a significant LR advantage (Wilcoxon p < 0.05).

## Results

**We find no statistically significant naive Bayes advantage at small training sizes, in either task or either
hyperparameter setting. Logistic regression is significantly better once there is more data.**

* **Small *m* (≤ 64):** no NB–LR difference is significant (Wilcoxon signed-rank test on 10 paired subsamples;
  the smallest p is 0.084). At the smallest sizes, *m* = 8 and 16, LR's mean error is nominally *lower* than NB's
  in all four task and hyperparameter combinations.
* **Larger *m*:** LR's error is below NB's in 9–10 of 10 subsamples (p ≤ 0.008) at *m* = 512 on the easy pair and at
  *m* = 128–512 on the hard pair, under both hyperparameter settings.
* **What m\* means:** m\* is the training size where the mean error curves cross. It is not a significance
  threshold. NB's nominal lead before m\* appears only at *m* = 64–128, is at most 0.0061 in test error
  (0.61 percentage points), and is not statistically significant (p ≥ 0.16 at every such *m*).

![Learning curves: hyperparameters tuned per subsample](figures/learning_curves.png)

Test error as mean over 10 subsamples per *m*; the shaded bands in this figure are ±1 standard error of the mean
(sample SD / √10) over those subsamples. (The live demo's chart shows ±1 SD instead and says so.) At *m* = all there
is a single run, so its band has zero width. The dotted vertical line marks m\*.
The fixed-hyperparameter version is [`figures/learning_curves_fixed_hp.png`](figures/learning_curves_fixed_hp.png).

| Task | Hyperparameters | First *m* where LR's mean error is lower | m\* (mean curves cross) | First *m* with a significant LR advantage (p < 0.05) |
|---|---|---|---|---|
| Easy: hockey vs. space | tuned per subsample | 8 | 256 | 512 |
| Easy: hockey vs. space | fixed (α = 1, C_LR = 10, C_SVM = 1) | 8 | 256 | 512 |
| Hard: IBM PC vs. Mac hardware | tuned per subsample | 8 | 128 | 128 |
| Hard: IBM PC vs. Mac hardware | fixed (α = 1, C_LR = 10, C_SVM = 1) | 8 | none (LR ahead from *m* = 8) | 128 |

**Fixed vs. tuned:** tuning α and C on each subsample instead of fixing them does not change the conclusion. Both
settings have the same significant sizes (easy: 512; hard: 128–512). The one place where m\* differs (hard pair: 128
when tuned, none when fixed) comes from NB's 0.0032 lead at *m* = 64 in the tuned run (p = 1.0), which is not a
meaningful difference.

**Interpretation.** This suggests that L2-regularized logistic regression on TF-IDF features closes the
small-sample gap that Ng & Jordan's analysis of plain logistic regression predicts. Regularization (with C chosen
by cross-validation) and TF-IDF weighting are plausible reasons. The [Ablations](#ablations) section tests them; it
does not isolate either one.

**Caveats.** Each *m* has only 10 paired subsamples (Ng & Jordan averaged over 1000 random splits) and we test two
newsgroup pairs. The p-values are not corrected for multiple comparisons (7 sizes per setting): the hard-pair result
at *m* = 128 with tuned hyperparameters (p = 0.0077) would not survive a Bonferroni correction (cutoff 0.0071), while
the p = 0.0020 results would. *m* = all is a single run, so it has no p-value. Per-*m* win counts and p-values are in
`models/results.json` and the notebook output.

## Ablations

Both ablations use the same 10 paired subsamples and *m* grid as the main pipeline. Code: the new functions in
[`src/nbvslr.py`](src/nbvslr.py) and [`notebooks/ablations.ipynb`](notebooks/ablations.ipynb). Outputs:
[`models/ablations.json`](models/ablations.json) and [`figures/ablation_rq4.png`](figures/ablation_rq4.png) (RQ4);
[`models/vocab_rq3.json`](models/vocab_rq3.json) and [`figures/vocab_rq3.png`](figures/vocab_rq3.png) (RQ3).
**The multiclass extension (RQ5) was not run.**

### RQ4: representation vs. regularization

Each LR variant is compared with NB on counts, on the same subsample. The TF-IDF baseline is the tuned run from
`models/results.json`.
* **LR on TF-IDF, C tuned** (baseline; grid unchanged).
* **LR on raw counts, same vocabulary, C tuned** over {0.01, 0.1, 1, 10, 100, 1000}. This grid is wider because counts
  are on a different scale.
* **LR on TF-IDF, C = 1e4** (near-unregularized, *max_iter* 5000).

| Pair | LR variant | Mean error *m* = 8 (NB / LR) | Mean error *m* = 512 (NB / LR) | LR wins of 10, *m* = 8 / 16 / 512 | Last mean crossing (LR takes the lead) | p < 0.05 (winner) | Survives Bonferroni 0.0071 |
|---|---|---|---|---|---|---|---|
| Easy | TF-IDF, C tuned (baseline) | 0.283 / 0.244 | 0.061 / 0.054 | 6 / 7 / 10 | 256 | 512 (LR) | 512 (LR) |
| Easy | counts, C tuned | 0.283 / 0.249 | 0.061 / 0.066 | 6 / 6 / 2 | 1162 (all data only) | 128, 256, 512 (NB) | none |
| Easy | TF-IDF, C = 1e4 | 0.283 / 0.256 | 0.061 / 0.072 | 5 / 7 / 4 | none; NB ahead on mean from *m* = 32 | 256 (NB) | 256 (NB) |
| Hard | TF-IDF, C tuned (baseline) | 0.414 / 0.410 | 0.204 / 0.174 | 5 / 8 / 10 | 128 | 128, 256, 512 (LR) | 256, 512 (LR) |
| Hard | counts, C tuned | 0.414 / 0.405 | 0.204 / 0.187 | 5 / 5 / 8 | 64 | 256, 512 (LR) | none |
| Hard | TF-IDF, C = 1e4 | 0.414 / 0.410 | 0.204 / 0.180 | 4 / 7 / 9 | none; LR ahead at every *m* | 128, 256, 512 (LR) | 128, 256, 512 (LR) |

p-values are Wilcoxon signed-rank tests over the 10 paired subsamples, uncorrected unless noted. The "all" point is a
single run and has no p-value. Each variant has 7 tested sizes. Across all 42 tests (3 variants × 2 pairs × 7 sizes)
the Bonferroni cutoff would be 0.0012, and none of the results above survive it.

*Counts grid.* The boundary is still hit. Across the 71 fits per pair, C was chosen as follows. Easy: 0.01 in 49,
0.1 in 19, 1 in 2, 1000 in 1. Hard: 0.01 in 29, 0.1 in 26, 1 in 12, 10 in 3, 100 in 1. The lower edge (C = 0.01) is
the most common choice on both pairs, so the counts results depend partly on this grid.

*Convergence.* No convergence warnings were recorded in any RQ4 variant (all fits converged). The TF-IDF baseline
runs come from `models/results.json`, which does not record convergence fields.

**Plain answers.**
* **Does NB win at small *m*?** Not significantly. At *m* = 8, every LR variant has a lower mean error than NB on both
  pairs, but none of the 6 comparisons at *m* = 8 is significant (smallest p = 0.26). At *m* = 32 no LR variant is
  significantly different from NB on either pair (smallest p = 0.21). NB's mean error is nominally lower at *m* = 32
  for three variants (counts on easy and hard, and C = 1e4 on easy).
* **Against LR on counts:** on easy, LR on counts has a higher mean error than NB at *m* = 32–512, and NB is
  significantly better at *m* = 128–512 (p = 0.015–0.044). With C tuned per subsample in both cases, TF-IDF has
  lower error than counts at *m* = 512 on both pairs.
* **Against near-unregularized LR:** on easy, C = 1e4 is nominally behind NB from *m* = 32 onward, and NB is
  significantly better at *m* = 256 (9 of 10 subsamples, p = 0.006, which survives Bonferroni). On hard, C = 1e4 is
  ahead of NB at every *m* and significantly ahead at *m* = 128–512.
* **Representation or regularization?** Neither factor accounts for LR's early edge. The nominal *m* = 8 advantage
  appears in all three LR variants, including raw counts and C = 1e4, and none of them is significant there. At
  *m* = 512, the tuned TF-IDF baseline is the best LR variant on both pairs, and each change (counts instead of TF-IDF,
  or C = 1e4 instead of the tuned C) raises the error on easy. The 10-subsample design cannot separate the two factors.

### RQ3: vocabulary size (small version)

Vocabulary caps p ∈ {500, 2000, full} (*max_features* fit on unlabeled training text). Fixed hyperparameters
(α = 1, C_LR = 10). SVM was dropped. Full-vocabulary results reuse the fixed-HP runs in `models/results.json`; a
recomputation matched them exactly. *m*\_eps is the smallest *m* from which the mean error stays within eps of that
model's full-data error for every larger *m* in the grid. "not reached" means no such *m* exists in the grid.

| Pair | Model | p | Full-data error | *m*\_eps (eps = 0.02) | *m*\_eps (eps = 0.01) |
|---|---|---|---|---|---|
| Easy | NB | 500 | 0.0845 | 256 | 512 |
| Easy | NB | 2,000 | 0.0643 | 256 | 512 |
| Easy | NB | 9,623 | 0.0605 | 128 | 256 |
| Easy | LR | 500 | 0.0996 | 128 | 256 |
| Easy | LR | 2,000 | 0.0517 | 512 | not reached |
| Easy | LR | 9,623 | 0.0467 | 512 | 512 |
| Hard | NB | 500 | 0.2304 | 512 | 512 |
| Hard | NB | 2,000 | 0.1918 | 512 | not reached |
| Hard | NB | 4,757 | 0.1802 | not reached | not reached |
| Hard | LR | 500 | 0.1815 | not reached | not reached |
| Hard | LR | 2,000 | 0.1519 | not reached | not reached |
| Hard | LR | 4,757 | 0.1467 | not reached | not reached |

**Reading.** The results are inconclusive for the paper's prediction. On easy, NB's *m*\_eps does not grow with p
(256, 256, 128 at eps = 0.02), and LR's grows from 128 to 512 between p = 500 and p = 2,000 and then stays flat.
On hard, the band is mostly not reached within *m* = 512. Three values of p cannot separate log p from linear p, the
full-data error is only a proxy for the asymptote (the largest training size is about 1,160), and the grid doubles
at each step. So the results are not consistent with a clear growth of required *m* with p, and they do not test
the O(log p) vs. O(p) claim.

## Reference

Ng, A. Y., & Jordan, M. I. (2002). On discriminative vs. generative classifiers: A comparison of logistic
regression and naive Bayes. *Advances in Neural Information Processing Systems 14*, 841–848.
