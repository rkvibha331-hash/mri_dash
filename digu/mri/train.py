"""python train.py --data DIR   (DIR contains Training/<class>/ and Testing/<class>/)"""
import argparse, hashlib, json, time, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, cv2
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay, roc_auc_score)
import core

def load_split(folder, seen):
    X, thumbs, y, skipped, t = [], [], [], 0, 0.0
    for label in core.CLASSES:
        for path in sorted((folder / label).glob("*")):
            data = path.read_bytes(); h = hashlib.md5(data).hexdigest()
            if h in seen: skipped += 1; continue
            try: rgb, _ = core.load_image(data)
            except ValueError: skipped += 1; continue
            seen.add(h)
            start = time.perf_counter(); X.append(core.extract_features(rgb)); t += time.perf_counter() - start
            thumbs.append(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32)).ravel() / 255)
            y.append(label)
    if not y: raise SystemExit(f"No images found in {folder}")
    return pd.DataFrame(X), np.array(thumbs), np.array(y), skipped, 1000 * t / len(y)

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs"))
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
seen = set()  # shared, so exact copies of training files are removed from the test set
Xtr, Ttr, ytr, sk1, _ = load_split(Path(a.data) / "Training", seen)
Xte, Tte, yte, sk2, feat_ms = load_split(Path(a.data) / "Testing", seen)
Xtr.assign(label=ytr).to_csv(out / "train_features.csv", index=False)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
def search(clf, grid):
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif), clf)
    grid = {**grid, "selectkbest__k": sorted({min(k, Xtr.shape[1]) for k in (100, 10000)})}
    return GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)

models = {
    "Baseline: raw pixels + LogReg": (GridSearchCV(LogisticRegression(max_iter=3000), {"C": [0.01, 0.1]}, cv=cv, scoring="f1_macro"), Ttr, Tte),
    "Features + LogReg": (search(LogisticRegression(max_iter=3000), {"logisticregression__C": [0.1, 1]}), Xtr, Xte),
    "Features + SVM": (search(SVC(), {"svc__C": [1, 10]}), Xtr, Xte),
    "Features + RandomForest": (search(RandomForestClassifier(random_state=42), {"randomforestclassifier__n_estimators": [300]}), Xtr, Xte),
}
rows, fitted = [], {}
for name, (m, tr, te) in models.items():
    s = time.perf_counter(); m.fit(tr, ytr)
    if not hasattr(m.best_estimator_, "predict_proba"):  # SVM: calibrate probabilities after the search
        m.best_estimator_ = CalibratedClassifierCV(m.best_estimator_, ensemble=False).fit(tr, ytr)
    fit_s = time.perf_counter() - s
    s = time.perf_counter(); pred = m.best_estimator_.predict(te); ms = 1000 * (time.perf_counter() - s) / len(yte)
    prob = m.best_estimator_.predict_proba(te)
    rows.append({"model": name, "cv_macro_f1": m.best_score_, "test_accuracy": accuracy_score(yte, pred),
                 "test_macro_f1": f1_score(yte, pred, average="macro"),
                 "test_auc_ovr": roc_auc_score(yte, prob, multi_class="ovr", labels=m.best_estimator_.classes_),
                 "fit_seconds": fit_s, "predict_ms_per_image": ms})
    fitted[name] = (m, pred)
res = pd.DataFrame(rows); res.to_csv(out / "model_comparison.csv", index=False); print(res.round(4).to_string(index=False))

# Selection uses cross-validation only; the test set never chooses the model
best = res[res.model.str.startswith("Features")].sort_values("cv_macro_f1", ascending=False).model.iloc[0]
m, pred = fitted[best]
(out / "report.txt").write_text(classification_report(yte, pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(yte, pred, labels=core.CLASSES, xticks_rotation=30)
plt.title(best); plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150)
joblib.dump(m.best_estimator_, out / "model.joblib", compress=3)
json.dump({"selected": best, "train_n": len(ytr), "test_n": len(yte), "skipped_or_duplicate": sk1 + sk2,
           "feature_ms_per_image": feat_ms, "model_kb": (out / "model.joblib").stat().st_size / 1024},
          open(out / "summary.json", "w"), indent=2)
print("Selected:", best)
