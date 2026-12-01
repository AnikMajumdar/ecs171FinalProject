# Does Naive Bayes Still Win Early?
### Revisiting the Generative–Discriminative Trade-off on High-Dimensional Text

ECS 171 (Machine Learning), UC Davis, Fall 2026
Team: Sahana Narayan (team leader), Anik Majumdar, Wenjia Tan

Ng & Jordan (2002) showed that naive Bayes (generative) approaches its asymptotic error after
O(log p) training examples, while logistic regression (discriminative) needs O(p) examples but reaches
a lower asymptotic error. So naive Bayes should win with little data and logistic regression should win with more.
Their experiments used small, low-dimensional UCI datasets. **We test the claim on high-dimensional text**
(20 Newsgroups, p in the thousands to tens of thousands) using the modern versions of both models:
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
├── figures/                     # learning_curves.png (created by the notebook)
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/AnikMajumdar/ecs171FinalProject.git
cd ecs171FinalProject
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the results

1. Open `notebooks/train_and_export.ipynb` in Jupyter or VS Code and run all cells (about 1–3 minutes).
   The first run downloads 20 Newsgroups (~14 MB) through scikit-learn.
2. The notebook writes:
   * `models/demo_bundle.joblib`: the trained models for every task and training size
   * `models/results.json`: tuned hyperparameters, learning curves, crossover points
   * `figures/learning_curves.png`: the learning-curve figure

## Run the live demo

```bash
python app/app.py
```
Then open **http://127.0.0.1:5000**.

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
* **Tuning:** 5-fold stratified CV on the training set for NB α ∈ {0.01, 0.03, 0.1, 0.3, 1},
  LR C ∈ {0.1, 1, 10, 100}, SVM C ∈ {0.01, 0.1, 1, 10}.
* **Learning curves:** *m* ∈ {8, 16, 32, 64, 128, 256, 512, all}, 10 stratified subsamples per *m*
  (all models get the same subsample), mean ± std test error and macro-F1.
* **Crossover m\*:** the smallest *m* after which LR's mean error stays below NB's for every larger *m*.

## Reference

Ng, A. Y., & Jordan, M. I. (2002). On discriminative vs. generative classifiers: A comparison of logistic
regression and naive Bayes. *Advances in Neural Information Processing Systems 14*, 841–848.
