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
│   └── train_and_export.ipynb   # tuning, learning curves, crossover m*, model export
├── src/
│   ├── nbvslr.py                # shared code: data loading, features, models, CV, learning curves, inference
│   └── predict.py               # command-line inference with the exported models
├── app/
│   ├── app.py                   # Flask web app for the live demo
│   ├── templates/index.html     # demo page (input → model → output)
│   └── static/style.css
├── models/                      # demo_bundle.joblib + results.json (created by the notebook)
├── figures/                     # learning_curves.png, learning_curves_fixed_hp.png (created by the notebook)
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/AnikMajumdar/ecs171FinalProject.git
cd ecs171FinalProject
python3 -m venv .venv              # Windows: python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.9.6. The package versions are pinned so the trained models in `models/` load exactly as saved.

## Reproduce the results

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

Test error as mean over 10 subsamples per *m*; the shaded bands are ±1 standard deviation over those subsamples
(not the standard error; the table above uses SE). At *m* = all there is a single run, so its band has zero width.
The dotted vertical line marks m\*.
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
by cross-validation) and TF-IDF weighting are plausible reasons, but we did not run an ablation, so this is a
hypothesis, not a result.

**Caveats.** Each *m* has only 10 paired subsamples (Ng & Jordan averaged over 1000 random splits) and we test two
newsgroup pairs. The p-values are not corrected for multiple comparisons (7 sizes per setting): the hard-pair result
at *m* = 128 with tuned hyperparameters (p = 0.0077) would not survive a Bonferroni correction (cutoff 0.0071), while
the p = 0.0020 results would. *m* = all is a single run, so it has no p-value. Per-*m* win counts and p-values are in
`models/results.json` and the notebook output.

## Reference

Ng, A. Y., & Jordan, M. I. (2002). On discriminative vs. generative classifiers: A comparison of logistic
regression and naive Bayes. *Advances in Neural Information Processing Systems 14*, 841–848.
