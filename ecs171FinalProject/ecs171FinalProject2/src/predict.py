"""Command-line inference with the exported models.

Examples (from the repo root):
    python src/predict.py "The goalie made 40 saves in overtime"
    python src/predict.py --pair hard --m 32 "My Powerbook won't boot after adding RAM"
    python src/predict.py --pair easy --evaluate          # accuracy on the held-out test set
"""
import argparse
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import nbvslr as nv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="document to classify")
    ap.add_argument("--pair", choices=list(nv.PAIRS), default="easy")
    ap.add_argument("--m", type=int, default=None, help="training size (default: full training set)")
    ap.add_argument("--evaluate", action="store_true", help="score every model on the test set")
    args = ap.parse_args()

    bundle = joblib.load(ROOT / "models" / "demo_bundle.joblib")
    sizes = bundle["pairs"][args.pair]["sizes"]
    m = sizes[-1] if args.m is None else min(sizes, key=lambda s: abs(s - args.m))
    print(f"task: {bundle['pairs'][args.pair]['label']}   training size m = {m}   (available: {sizes})")

    if args.evaluate:
        for k, v in nv.evaluate(bundle, args.pair, m).items():
            print(f"  {nv.MODEL_NAMES[k]:20s} test accuracy = {v['accuracy']:.3f}  (n = {v['n']})")
    if args.text:
        r = nv.predict_one(bundle, args.pair, m, args.text)
        for k in ("mnb", "lr"):
            probs = ", ".join(f"{c}: {p:.3f}" for c, p in r[k]["probs"].items())
            print(f"  {nv.MODEL_NAMES[k]:20s} -> {r[k]['pred']:16s} ({probs})")
        print(f"  {nv.MODEL_NAMES['svm']:20s} -> {r['svm']['pred']:16s} (margin {r['svm']['margin']:.2f})")
    if not (args.text or args.evaluate):
        ap.print_help()


if __name__ == "__main__":
    main()
