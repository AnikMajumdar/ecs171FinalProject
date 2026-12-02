"""Shared code for the ECS 171 project: Naive Bayes vs. Logistic Regression on 20 Newsgroups.

Used by notebooks/train_and_export.ipynb (training, tuning, learning curves, export)
and by app/app.py + src/predict.py (inference for the live demo).

Setup follows the mid-quarter report:
  * official date-based train/test split from sklearn's fetch_20newsgroups
  * headers, footers and quoted replies removed; empty documents dropped from training
  * lowercase, English stop words removed, min_df = 2
  * Multinomial NB on bag-of-words counts, L2-regularized LR on TF-IDF
  * a linear SVM on TF-IDF as a third (discriminative, non-probabilistic) comparison model
  * the vocabulary is fit on the pair's full *unlabeled* training text, so p is fixed
    across training sizes m (no labels are used to build it, and the test set is never used)
  * hyperparameters are tuned per (m, seed) subsample by stratified CV on that subsample's
    training data only; a fixed setting (FIXED_HP) is kept as a robustness comparison
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from scipy.stats import wilcoxon

PAIRS = {
    "easy": {
        "label": "Easy: hockey vs. space",
        "categories": ["rec.sport.hockey", "sci.space"],
        "short": ["Hockey", "Space"],
    },
    "hard": {
        "label": "Hard: IBM PC vs. Mac hardware",
        "categories": ["comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware"],
        "short": ["IBM PC hardware", "Mac hardware"],
    },
}

# Training sizes for the learning curves (log-spaced). None = all training documents.
TRAIN_SIZES = [8, 16, 32, 64, 128, 256, 512, None]
N_REPEATS = 10
VEC_KW = dict(lowercase=True, stop_words="english", min_df=2)
REMOVE = ("headers", "footers", "quotes")
# Fixed hyperparameters from the mid-quarter report; used for the robustness comparison.
FIXED_HP = dict(alpha=1.0, C_lr=10.0, C_svm=1.0)


# ----------------------------------------------------------------------------- data
def load_pair(pair: str):
    """Return (X_train, y_train, X_test, y_test, class_names) for a binary topic pair.

    The categories are sorted alphabetically by sklearn, so class 0/1 follow PAIRS[pair]["categories"].
    """
    cats = PAIRS[pair]["categories"]
    tr = fetch_20newsgroups(subset="train", categories=cats, remove=REMOVE)
    te = fetch_20newsgroups(subset="test", categories=cats, remove=REMOVE)
    keep = [i for i, t in enumerate(tr.data) if t.strip()]  # drop empty docs from training
    X_train = [tr.data[i] for i in keep]
    y_train = np.asarray(tr.target)[keep]
    return X_train, y_train, list(te.data), np.asarray(te.target), list(tr.target_names)


def fit_vectorizers(X_train_text):
    """Fit the count (for MNB) and TF-IDF (for LR/SVM) vocabularies on unlabeled training text."""
    count = CountVectorizer(**VEC_KW).fit(X_train_text)
    tfidf = TfidfVectorizer(**VEC_KW).fit(X_train_text)
    # Drop the (large, unneeded) set of pruned terms so the saved files stay small.
    count.stop_words_ = None
    tfidf.stop_words_ = None
    return count, tfidf


# --------------------------------------------------------------------------- models
def make_models(alpha=1.0, C_lr=10.0, C_svm=1.0):
    return {
        "mnb": MultinomialNB(alpha=alpha),
        "lr": LogisticRegression(C=C_lr, max_iter=2000, solver="liblinear"),  # L2 penalty is the default
        "svm": LinearSVC(C=C_svm, max_iter=5000, random_state=0),
    }


MODEL_NAMES = {"mnb": "Multinomial NB", "lr": "Logistic Regression", "svm": "Linear SVM"}
USES = {"mnb": "count", "lr": "tfidf", "svm": "tfidf"}  # which features each model gets


def tune(Xc, Xt, y, seed=0):
    """Stratified CV on the given training data only (never the test set). Returns best hyperparameters
    and CV scores. Uses up to 5 folds, capped at the smallest class count so small subsamples work."""
    n_splits = min(5, int(np.bincount(y).min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    grids = {
        "mnb": (MultinomialNB(), {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0]}, Xc),
        "lr": (LogisticRegression(max_iter=2000, solver="liblinear"), {"C": [0.1, 1, 10, 100]}, Xt),
        "svm": (LinearSVC(max_iter=5000, random_state=0), {"C": [0.01, 0.1, 1, 10]}, Xt),
    }
    best = {}
    for key, (est, grid, X) in grids.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="accuracy", n_jobs=-1).fit(X, y)
        best[key] = {"params": gs.best_params_, "cv_accuracy": float(gs.best_score_)}
    return best


def subsample(y, m, seed):
    """Stratified subsample of size m (indices). m=None or m>=len(y) means all of it."""
    idx = np.arange(len(y))
    if m is None or m >= len(y):
        return idx
    sub, _ = train_test_split(idx, train_size=m, stratify=y, random_state=seed)
    return sub


def learning_curves(Xc, Xt, y, Xc_te, Xt_te, y_te, tuned=True, sizes=TRAIN_SIZES, repeats=N_REPEATS):
    """Test error and macro-F1 for every (m, seed) run and model.

    tuned=True: hyperparameters are chosen by CV on that subsample's training data only.
    tuned=False: every run uses FIXED_HP.
    All models get the same subsample at each (m, seed), so comparisons are paired.
    Returns one record per run: {"m", "seed", "hp", "err", "f1"}.
    """
    runs = []
    for m in sizes:
        reps = 1 if (m is None or m >= len(y)) else repeats
        for seed in range(reps):
            idx = subsample(y, m, seed)
            hp = best_hp(tune(Xc[idx], Xt[idx], y[idx], seed)) if tuned else dict(FIXED_HP)
            rec = {"m": int(len(idx)), "seed": seed, "hp": hp, "err": {}, "f1": {}}
            for k, clf in make_models(**hp).items():
                Xtr, Xte = (Xc, Xc_te) if USES[k] == "count" else (Xt, Xt_te)
                clf.fit(Xtr[idx], y[idx])
                pred = clf.predict(Xte)
                rec["err"][k] = float(np.mean(pred != y_te))
                rec["f1"][k] = float(f1_score(y_te, pred, average="macro"))
            runs.append(rec)
    return runs


def summarize(runs, a="mnb", b="lr"):
    """Per training size: mean / SD / SE of each model's test error, paired LR-vs-NB win count,
    and the Wilcoxon signed-rank p-value over seeds. Returns curves in the app's format plus a table."""
    by_m = {}
    for r in runs:
        by_m.setdefault(r["m"], []).append(r)
    ms = list(by_m)
    curves = {k: {"m": ms, "err_mean": [], "err_std": [], "err_se": [], "f1_mean": []} for k in MODEL_NAMES}
    table = []
    for m in ms:
        rs = by_m[m]
        for k in MODEL_NAMES:
            e = np.array([r["err"][k] for r in rs])
            sd = float(e.std(ddof=1)) if len(e) > 1 else 0.0
            curves[k]["err_mean"].append(float(e.mean()))
            curves[k]["err_std"].append(sd)
            curves[k]["err_se"].append(sd / np.sqrt(len(e)))
            curves[k]["f1_mean"].append(float(np.mean([r["f1"][k] for r in rs])))
        ea = np.array([r["err"][a] for r in rs])
        eb = np.array([r["err"][b] for r in rs])
        diff = eb - ea
        # Wilcoxon needs at least one non-zero paired difference; otherwise report None.
        p = float(wilcoxon(ea, eb).pvalue) if (len(rs) > 1 and np.any(diff != 0)) else None
        table.append({"m": m, "n_seeds": len(rs), "lr_wins": int(np.sum(diff < 0)), "p_wilcoxon": p})
    return {"curves": curves, "table": table, **crossover_info(curves, a, b)}


def crossover_info(curves, a="mnb", b="lr"):
    """crossover: smallest m after which LR's mean error stays below NB's (None if LR never
    overtakes NB, or if LR is already ahead at the smallest m). first_lr_ahead: first m where LR is ahead."""
    ms, ea, eb = curves[a]["m"], curves[a]["err_mean"], curves[b]["err_mean"]
    ahead = [eb[i] < ea[i] for i in range(len(ms))]
    first = next((ms[i] for i in range(len(ms)) if ahead[i]), None)
    i = len(ms)
    while i > 0 and ahead[i - 1]:
        i -= 1  # i = start of the trailing run of LR-ahead points
    cx = ms[i] if 0 < i < len(ms) else None
    return {"crossover": cx, "first_lr_ahead": first}


def best_hp(tuned):
    return dict(
        alpha=tuned["mnb"]["params"]["alpha"],
        C_lr=tuned["lr"]["params"]["C"],
        C_svm=tuned["svm"]["params"]["C"],
    )


# ------------------------------------------------------------------------ inference
def predict_one(bundle, pair, m, text, top_k=6):
    """Run every model for (pair, m) on one document. Returns a JSON-friendly dict."""
    p = bundle["pairs"][pair]
    Xc = p["count_vec"].transform([text])
    Xt = p["tfidf_vec"].transform([text])
    vocab_c = p["count_vec"].get_feature_names_out()
    vocab_t = p["tfidf_vec"].get_feature_names_out()
    models = p["models"][m]
    classes = p["short"]
    res = {}

    # Multinomial NB: per-word evidence = count * (log P(w|c1) - log P(w|c0))
    mnb = models["mnb"]
    prob = mnb.predict_proba(Xc)[0]
    contrib = Xc.multiply(mnb.feature_log_prob_[1] - mnb.feature_log_prob_[0]).tocsr()
    res["mnb"] = _pack(prob, contrib, vocab_c, classes, top_k)

    # Logistic regression: per-word evidence = coef * tfidf value
    lr = models["lr"]
    prob = lr.predict_proba(Xt)[0]
    contrib = Xt.multiply(lr.coef_[0]).tocsr()
    res["lr"] = _pack(prob, contrib, vocab_t, classes, top_k)

    # Linear SVM: no probabilities; report the signed margin instead
    svm = models["svm"]
    score = float(svm.decision_function(Xt)[0])
    res["svm"] = {"pred": classes[int(score > 0)], "pred_idx": int(score > 0), "margin": score}

    res["n_known_words"] = int(Xc.nnz)
    return res


def _pack(prob, contrib, vocab, classes, top_k):
    vals, cols = contrib.data, contrib.indices
    order = np.argsort(vals)
    to1 = [(vocab[cols[i]], float(vals[i])) for i in order[::-1][:top_k] if vals[i] > 0]
    to0 = [(vocab[cols[i]], float(vals[i])) for i in order[:top_k] if vals[i] < 0]
    k = int(np.argmax(prob))
    return {
        "pred": classes[k],
        "pred_idx": k,
        "probs": {classes[0]: float(prob[0]), classes[1]: float(prob[1])},
        "words": {classes[1]: to1, classes[0]: to0},
    }


def evaluate(bundle, pair, m):
    """Accuracy of each saved model (pair, m) on the full held-out test set, computed live."""
    p = bundle["pairs"][pair]
    Xc = p["count_vec"].transform(p["test_text"])
    Xt = p["tfidf_vec"].transform(p["test_text"])
    y = np.asarray(p["test_y"])
    out = {}
    for k, clf in p["models"][m].items():
        pred = clf.predict(Xc if USES[k] == "count" else Xt)
        out[k] = {"accuracy": float(np.mean(pred == y)), "n": int(len(y))}
    return out


def find_showcase(pair_bundle, m_small, limit=15):
    """Hand-picked held-out posts for the live demo: at a small training size NB is right and
    LR is wrong, and with the full training set both are right. These are cherry-picked
    counterexamples, not typical behavior.
    Uses only readable posts (150-1500 characters). Returns test-set indices, best examples first."""
    p = pair_bundle
    text, y = p["test_text"], np.asarray(p["test_y"])
    Xc, Xt = p["count_vec"].transform(text), p["tfidf_vec"].transform(text)
    small, full = p["models"][m_small], p["models"][p["sizes"][-1]]
    nb_s, lr_s = small["mnb"].predict_proba(Xc), small["lr"].predict_proba(Xt)
    ok = ((nb_s.argmax(1) == y) & (lr_s.argmax(1) != y)
          & (full["mnb"].predict(Xc) == y) & (full["lr"].predict(Xt) == y))
    ok &= np.array([150 <= len(t.strip()) <= 1500 for t in text])
    idx = np.flatnonzero(ok)
    margin = nb_s[idx, y[idx]] - lr_s[idx, y[idx]]  # how much more NB believes the right answer
    return idx[np.argsort(-margin)][:limit].tolist()
