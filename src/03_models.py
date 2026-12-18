"""
Stage 3 - Modeling: baseline, supervised and unsupervised learning on CIC-IDS2017.

Usage (from the project root, after 01_clean.py):
    python src/03_models.py

Design
------
* 70/30 stratified train/test split on the 8 traffic classes (seed 42).
* The TEST set keeps the real class mix (83% benign) so false-positive rates are realistic.
* Models train on a stratified sample of the training split (all rows of tiny classes kept)
  so the script runs on a laptop in minutes.
* Supervised   : Majority-class baseline, Logistic Regression, Decision Tree,
                 Random Forest, Histogram Gradient Boosting  (binary AND 8-class)
* Unsupervised : K-Means (no labels used for fitting; clusters named afterwards)
                 Isolation Forest trained on BENIGN traffic only (anomaly detection)

Outputs
-------
    models/*.joblib                      fitted models used by the dashboard
    reports/metrics_binary.csv           one row per model, all metrics
    reports/metrics_multiclass.csv       per-model macro/weighted F1
    reports/per_class_f1.csv             F1 for every class x model
    reports/model_results.json           everything else (confusion matrices, CV, clusters)
    figures/fig08..fig16                 modeling figures
"""
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEED = 42
TRAIN_SAMPLE = 400_000          # rows used to fit models (raise if your PC has the RAM/time)
SMALL_CLASS_KEEP_ALL = ["BruteForce", "WebAttack", "Bot", "Rare"]
FAMILY_ORDER = ["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare"]
COLORS = {"Benign": "#9a9a9a", "DoS": "#257de0", "DDoS": "#f47230", "PortScan": "#00b894",
          "BruteForce": "#f2a600", "WebAttack": "#ee7fac", "Bot": "#008a17", "Rare": "#6a4ce2"}
MODEL_COLORS = {"Baseline (majority)": "#9a9a9a", "Logistic Regression": "#257de0",
                "Decision Tree": "#f47230", "Random Forest": "#00b894",
                "Gradient Boosting": "#f2a600", "K-Means": "#ee7fac",
                "Isolation Forest": "#6a4ce2"}
SUPERVISED = ["Baseline (majority)", "Logistic Regression", "Decision Tree", "Random Forest",
              "Gradient Boosting"]
UNSUPERVISED = ["K-Means", "Isolation Forest"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# scikit-learn 1.10 deprecates C in favour of alpha; keep C=1.0 so results match the official run
LR_STRENGTH = {"C": 1.0}
import warnings
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
for d in ("models", "reports", "figures"):
    os.makedirs(d, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name):
    fig.savefig(os.path.join("figures", name), facecolor="white")
    plt.close(fig)


def log1p_clip(X):
    """Heavy-tailed byte/time counts -> log scale (negatives such as -1 window bytes -> 0)."""
    return np.log1p(np.clip(X, 0, None))


def scaled():
    return [FunctionTransformer(log1p_clip), StandardScaler()]


def binary_metrics(y_true, y_pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall (detection rate)": recall_score(y_true, y_pred, zero_division=0),
        "False positive rate": fp / (fp + tn),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, score) if score is not None else np.nan,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }
    return m


def main():
    results = {}
    df = pd.read_parquet("data/processed/cicids2017_clean.parquet")
    feats = [c for c in df.columns if c not in ("Label", "Day", "Session", "Family", "is_attack")]
    results["n_features"] = len(feats)

    # ------------------------------------------------------------------ split
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.30, stratify=df["Family"],
                                      random_state=SEED)
    train, test = df.iloc[tr_idx], df.iloc[te_idx]
    small = train[train["Family"].isin(SMALL_CLASS_KEEP_ALL)]
    big = train[~train["Family"].isin(SMALL_CLASS_KEEP_ALL)]
    big = big.groupby("Family", group_keys=False).sample(
        frac=(TRAIN_SAMPLE - len(small)) / len(big), random_state=SEED)
    fit = pd.concat([big, small]).sample(frac=1, random_state=SEED)
    del df
    X_fit, X_test = fit[feats].to_numpy(), test[feats].to_numpy()
    yb_fit, yb_test = fit["is_attack"].to_numpy(), test["is_attack"].to_numpy()
    ym_fit, ym_test = fit["Family"].to_numpy(), test["Family"].to_numpy()
    results["split"] = {
        "train_split_rows": int(len(train)), "fit_sample_rows": int(len(fit)),
        "test_rows": int(len(test)),
        "fit_family_counts": fit["Family"].value_counts().to_dict(),
        "test_family_counts": test["Family"].value_counts().to_dict(),
        "test_attack_share": float(yb_test.mean()),
    }
    log(f"fit sample {len(fit):,} rows | test {len(test):,} rows")

    def make_models():
        return {
            "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": make_pipeline(*scaled(), LogisticRegression(
                max_iter=2000, random_state=SEED, **LR_STRENGTH)),
            "Decision Tree": DecisionTreeClassifier(max_depth=20, min_samples_leaf=2,
                                                    random_state=SEED),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=25,
                                                    min_samples_leaf=1, n_jobs=-1,
                                                    random_state=SEED),
            "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                                random_state=SEED),
        }

    # ============================================================ SUPERVISED: BINARY
    rows, roc = [], {}
    fitted_bin = {}
    for name, model in make_models().items():
        t0 = time.time(); model.fit(X_fit, yb_fit); t_fit = time.time() - t0
        t0 = time.time(); pred = model.predict(X_test); t_pred = time.time() - t0
        score = model.predict_proba(X_test)[:, 1]
        m = binary_metrics(yb_test, pred, score)
        m.update({"Model": name, "Type": "Supervised", "Train time (s)": t_fit,
                  "Predict time (s)": t_pred})
        rows.append(m)
        if name != "Baseline (majority)":
            fpr, tpr, _ = roc_curve(yb_test, score)
            keep = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
            roc[name] = (fpr[keep], tpr[keep])
        fitted_bin[name] = model
        log(f"binary  {name:22s} F1={m['F1']:.4f} recall={m['Recall (detection rate)']:.4f} "
            f"FPR={m['False positive rate']:.4f} AUC={m['ROC-AUC']:.4f} ({t_fit:.0f}s)")

    # 3-fold cross-validation on the fit sample (stability check)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    sub = np.random.default_rng(SEED).choice(len(X_fit), 120_000, replace=False)
    results["cv_f1_binary"] = {}
    for name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        s = cross_val_score(make_models()[name], X_fit[sub], yb_fit[sub], cv=cv, scoring="f1",
                            n_jobs=1)
        results["cv_f1_binary"][name] = {"mean": float(s.mean()), "std": float(s.std())}
        log(f"CV F1 {name}: {s.mean():.4f} ± {s.std():.4f}")

    # ============================================================ UNSUPERVISED
    prep = make_pipeline(*scaled()).fit(X_fit)
    Z_fit, Z_test = prep.transform(X_fit), prep.transform(X_test)

    # ---- K-Means: choose K with elbow + silhouette (labels NOT used) ----
    ks = list(range(2, 21))
    inertia, sil = [], []
    zs = Z_fit[np.random.default_rng(1).choice(len(Z_fit), 20_000, replace=False)]
    for k in ks:
        km = MiniBatchKMeans(n_clusters=k, random_state=SEED, n_init=5, batch_size=8192)
        km.fit(Z_fit)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(zs, km.predict(zs))))
    results["kmeans_selection"] = {"k": ks, "inertia": inertia, "silhouette": sil}
    K = 12
    kmeans = MiniBatchKMeans(n_clusters=K, random_state=SEED, n_init=10, batch_size=8192).fit(Z_fit)
    c_fit, c_test = kmeans.predict(Z_fit), kmeans.predict(Z_test)
    # Name each cluster AFTER fitting, by the majority label of the training points in it
    ctab = pd.crosstab(c_fit, fit["Family"])
    cluster_family = ctab.idxmax(axis=1).to_dict()
    cluster_attack_rate = (1 - ctab.get("Benign", 0) / ctab.sum(axis=1)).to_dict()
    km_pred = np.array([cluster_attack_rate[c] > 0.5 for c in c_test]).astype(int)
    km_score = np.array([cluster_attack_rate[c] for c in c_test])
    m = binary_metrics(yb_test, km_pred, km_score)
    m.update({"Model": "K-Means", "Type": "Unsupervised", "Train time (s)": np.nan,
              "Predict time (s)": np.nan})
    rows.append(m)
    fpr, tpr, _ = roc_curve(yb_test, km_score); roc["K-Means"] = (fpr, tpr)
    test_ct = pd.crosstab(pd.Series(c_test, name="cluster"), pd.Series(ym_test, name="Family"))
    purity = float(test_ct.max(axis=1).sum() / test_ct.values.sum())
    results["kmeans"] = {"K": K, "purity_test": purity,
                         "cluster_majority_family": {int(k): v for k, v in cluster_family.items()},
                         "cluster_attack_rate": {int(k): float(v) for k, v in cluster_attack_rate.items()},
                         "test_crosstab": test_ct.to_dict()}
    log(f"K-Means K={K}: purity={purity:.3f} F1={m['F1']:.4f} recall={m['Recall (detection rate)']:.4f} "
        f"FPR={m['False positive rate']:.4f}")

    # ---- Isolation Forest: trained on benign only; threshold = 95th pct of benign scores ----
    benign_fit = Z_fit[yb_fit == 0]
    t0 = time.time()
    iso = IsolationForest(n_estimators=200, max_samples=4096, contamination="auto",
                          random_state=SEED, n_jobs=-1).fit(benign_fit)
    t_fit = time.time() - t0
    s_fit_benign = -iso.score_samples(benign_fit)       # higher = more anomalous
    thr = float(np.quantile(s_fit_benign, 0.95))
    t0 = time.time(); iso_score = -iso.score_samples(Z_test); t_pred = time.time() - t0
    iso_pred = (iso_score > thr).astype(int)
    m = binary_metrics(yb_test, iso_pred, iso_score)
    m.update({"Model": "Isolation Forest", "Type": "Unsupervised", "Train time (s)": t_fit,
              "Predict time (s)": t_pred})
    rows.append(m)
    fpr, tpr, _ = roc_curve(yb_test, iso_score)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int)); roc["Isolation Forest"] = (fpr[keep], tpr[keep])
    iso_by_family = pd.Series(iso_pred).groupby(ym_test).mean().reindex(FAMILY_ORDER)
    results["isolation_forest"] = {"threshold": thr, "flag_rate_by_family": iso_by_family.to_dict()}
    log(f"IsoForest F1={m['F1']:.4f} recall={m['Recall (detection rate)']:.4f} "
        f"FPR={m['False positive rate']:.4f} AUC={m['ROC-AUC']:.4f}")

    mb = pd.DataFrame(rows).set_index("Model")
    mb.to_csv("reports/metrics_binary.csv")

    # ============================================================ SUPERVISED: 8-CLASS
    mrows, per_class, cms = [], {}, {}
    fitted_multi = {}
    for name, model in make_models().items():
        t0 = time.time(); model.fit(X_fit, ym_fit); t_fit = time.time() - t0
        pred = model.predict(X_test)
        mrows.append({"Model": name,
                      "Accuracy": accuracy_score(ym_test, pred),
                      "Macro F1": f1_score(ym_test, pred, average="macro", zero_division=0),
                      "Weighted F1": f1_score(ym_test, pred, average="weighted", zero_division=0),
                      "Macro recall": recall_score(ym_test, pred, average="macro", zero_division=0),
                      "Train time (s)": t_fit})
        per_class[name] = dict(zip(FAMILY_ORDER, f1_score(ym_test, pred, labels=FAMILY_ORDER,
                                                         average=None, zero_division=0)))
        cms[name] = confusion_matrix(ym_test, pred, labels=FAMILY_ORDER).tolist()
        fitted_multi[name] = model
        log(f"8-class {name:22s} macroF1={mrows[-1]['Macro F1']:.4f} acc={mrows[-1]['Accuracy']:.4f} ({t_fit:.0f}s)")
    # K-Means as a multiclass "classifier" via majority-family naming (for comparison)
    km_multi = np.array([cluster_family[c] for c in c_test])
    mrows.append({"Model": "K-Means", "Accuracy": accuracy_score(ym_test, km_multi),
                  "Macro F1": f1_score(ym_test, km_multi, average="macro", zero_division=0),
                  "Weighted F1": f1_score(ym_test, km_multi, average="weighted", zero_division=0),
                  "Macro recall": recall_score(ym_test, km_multi, average="macro", zero_division=0),
                  "Train time (s)": np.nan})
    per_class["K-Means"] = dict(zip(FAMILY_ORDER, f1_score(ym_test, km_multi, labels=FAMILY_ORDER,
                                                         average=None, zero_division=0)))
    mm = pd.DataFrame(mrows).set_index("Model")
    mm.to_csv("reports/metrics_multiclass.csv")
    pc = pd.DataFrame(per_class).T[FAMILY_ORDER]
    pc.to_csv("reports/per_class_f1.csv")
    results["confusion_multiclass"] = cms
    results["confusion_binary"] = {n: [[int(mb.loc[n, "TN"]), int(mb.loc[n, "FP"])],
                                       [int(mb.loc[n, "FN"]), int(mb.loc[n, "TP"])]] for n in mb.index}

    # feature importance (Random Forest, binary + multiclass)
    imp_b = pd.Series(fitted_bin["Random Forest"].feature_importances_, index=feats).sort_values(ascending=False)
    imp_m = pd.Series(fitted_multi["Random Forest"].feature_importances_, index=feats).sort_values(ascending=False)
    for s_, f_ in [(imp_b, "binary"), (imp_m, "multiclass")]:
        s_.rename_axis("Feature").rename("Importance").to_csv(f"reports/feature_importance_{f_}.csv")
    results["top10_importance_multiclass"] = imp_m.head(10).round(4).to_dict()

    # ---------------------------------------------------------- save models for the dashboard
    joblib.dump({"model": fitted_bin["Random Forest"], "features": feats}, "models/rf_binary.joblib", compress=3)
    joblib.dump({"model": fitted_multi["Random Forest"], "features": feats, "classes": FAMILY_ORDER},
                "models/rf_multiclass.joblib", compress=3)
    joblib.dump({"prep": prep, "model": iso, "threshold": thr, "features": feats},
                "models/isolation_forest.joblib", compress=3)
    joblib.dump({"prep": prep, "model": kmeans, "cluster_family": cluster_family,
                 "cluster_attack_rate": cluster_attack_rate, "features": feats},
                "models/kmeans.joblib", compress=3)
    # a small test sample for live predictions in the dashboard
    demo = test.groupby("Family", group_keys=False).sample(n=300, replace=True, random_state=SEED)
    demo = demo.drop_duplicates()
    demo[feats + ["Label", "Family", "is_attack"]].to_parquet("models/demo_flows.parquet")
    # ROC points for the dashboard
    pd.concat([pd.DataFrame({"Model": n, "FPR": f, "TPR": t}) for n, (f, t) in roc.items()]
              ).to_csv("reports/roc_points.csv", index=False)

    # ============================================================ FIGURES
    # fig08: binary comparison (recall, FPR, F1) for all models
    order = SUPERVISED + UNSUPERVISED
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, metric, title in zip(axes, ["Recall (detection rate)", "False positive rate", "F1"],
                                 ["Detection rate (recall) ↑", "False-positive rate ↓", "F1 score ↑"]):
        vals = mb.loc[order, metric].values
        y = np.arange(len(order))[::-1]
        ax.barh(y, vals, color=[MODEL_COLORS[o] for o in order], height=0.62)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=10, color=TEXT)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, 1.15 if metric != "False positive rate" else max(0.25, vals.max() * 1.3))
        ax.grid(axis="y", visible=False)
        ax.axhline(1.5, color="#bbbbbb", lw=1, ls="--")
    axes[0].set_yticks(np.arange(len(order))[::-1], order)
    fig.suptitle("Binary detection on the held-out test set (749k flows): supervised vs unsupervised",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, -0.02, "Dashed line separates supervised (top) from unsupervised (bottom) models.",
             color=MUTED, fontsize=10)
    fig.tight_layout()
    save(fig, "fig08_binary_model_comparison.png")

    # fig09: ROC curves
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for n, (f, t) in roc.items():
        auc = mb.loc[n, "ROC-AUC"]
        ax.plot(f, t, lw=2, color=MODEL_COLORS[n], label=f"{n} (AUC = {auc:.3f})",
                ls="-" if n in SUPERVISED else "--")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":", label="Random guess (AUC = 0.500)")
    ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("False-positive rate (log scale below 1%)"); ax.set_ylabel("True-positive rate (detection rate)")
    ax.set_title("ROC curves: supervised (solid) vs unsupervised (dashed)")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    save(fig, "fig09_roc_curves.png")

    # fig10: confusion matrices (best supervised model)
    best = mm.loc[SUPERVISED, "Macro F1"].idxmax()
    results["best_multiclass_model"] = best
    cm = np.array(cms[best]); cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 2.1]})
    cb = np.array(results["confusion_binary"]["Random Forest"])
    axes[0].imshow(cb / cb.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            pct = cb[i, j] / cb[i].sum()
            axes[0].text(j, i, f"{cb[i, j]:,}\n({pct:.2%})", ha="center", va="center", fontsize=11,
                         color="white" if pct > 0.5 else TEXT)
    axes[0].set_xticks([0, 1], ["Benign", "Attack"]); axes[0].set_yticks([0, 1], ["Benign", "Attack"])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual"); axes[0].grid(False)
    axes[0].set_title("Random Forest - binary", fontsize=12)
    axes[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(FAMILY_ORDER)):
        for j in range(len(FAMILY_ORDER)):
            if cm[i, j]:
                axes[1].text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]:,})" if i == j else f"{cm[i, j]:,}",
                             ha="center", va="center", fontsize=8,
                             color="white" if cmn[i, j] > 0.5 else TEXT)
    axes[1].set_xticks(range(8), FAMILY_ORDER, rotation=30); axes[1].set_yticks(range(8), FAMILY_ORDER)
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual"); axes[1].grid(False)
    axes[1].set_title(f"{best} - 8 classes (row-normalised, counts in brackets)", fontsize=12)
    fig.suptitle("Confusion matrices on the held-out test set", x=0.01, ha="left", fontsize=15,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig10_confusion_matrices.png")

    # fig11: per-class F1 heatmap (models x classes)
    show = [m for m in SUPERVISED if m != "Baseline (majority)"] + ["K-Means", "Baseline (majority)"]
    P = pc.loc[show]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.imshow(P.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(8), FAMILY_ORDER); ax.set_yticks(range(len(show)), show); ax.grid(False)
    ax.set_title("F1 score per traffic class (8-class task): rare classes separate the models")
    save(fig, "fig11_per_class_f1.png")

    # fig12: feature importance (multiclass RF)
    top = imp_m.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="#00b894", height=0.62)
    for i, v in enumerate(top.values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Mean decrease in impurity (Random Forest, 8-class)")
    ax.set_title("Top 15 features the Random Forest relies on")
    ax.grid(axis="y", visible=False)
    save(fig, "fig12_feature_importance.png")

    # fig13: K selection
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(ks, inertia, marker="o", color="#257de0", lw=2, ms=6)
    axes[0].set_title("Elbow method (inertia)", fontsize=12); axes[0].set_xlabel("K")
    axes[0].set_ylabel("Within-cluster sum of squares")
    axes[1].plot(ks, sil, marker="o", color="#f47230", lw=2, ms=6)
    axes[1].axvline(K, color="#999999", ls="--", lw=1)
    axes[1].text(K + 0.3, min(sil), f"chosen K = {K}", color=MUTED, fontsize=10)
    axes[1].set_title("Silhouette score (higher = better separated)", fontsize=12)
    axes[1].set_xlabel("K")
    fig.suptitle("Choosing K for K-Means without using labels", x=0.01, ha="left", fontsize=15,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig13_kmeans_choose_k.png")

    # fig14: cluster vs true family (row = cluster, normalised)
    ct = test_ct.reindex(columns=FAMILY_ORDER, fill_value=0)
    ctn = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.imshow(ctn.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            if ct.values[i, j]:
                ax.text(j, i, f"{ct.values[i, j]:,}", ha="center", va="center", fontsize=8.5,
                        color="white" if ctn.values[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(8), FAMILY_ORDER)
    ax.set_yticks(range(ct.shape[0]), [f"Cluster {c} → {cluster_family[c]}" for c in ct.index])
    ax.grid(False)
    ax.set_title(f"K-Means (K={K}) clusters vs true class on the test set - purity {purity:.1%}")
    save(fig, "fig14_kmeans_clusters_vs_class.png")

    # fig15: Isolation Forest flag rate per family
    f = iso_by_family
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f.values, color=[COLORS[k] for k in f.index], height=0.62)
    for yi, v in zip(y, f.values):
        ax.text(v + 0.01, yi, f"{v:.1%}", va="center", fontsize=10, color=TEXT)
    ax.set_yticks(y, f.index); ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of test flows flagged as anomalous")
    ax.set_title("Isolation Forest (trained on benign only): which attacks look 'unusual'?")
    ax.grid(axis="y", visible=False)
    save(fig, "fig15_isoforest_by_family.png")

    # fig16: shallow decision tree for interpretability (depth 3)
    small_tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X_fit, yb_fit)
    results["depth3_tree_test_f1"] = float(f1_score(yb_test, small_tree.predict(X_test)))
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(small_tree, feature_names=feats, class_names=["Benign", "Attack"], filled=True,
              rounded=True, impurity=False, proportion=True, fontsize=10, ax=ax)
    ax.set_title(f"How a depth-3 decision tree separates attacks (test F1 = {results['depth3_tree_test_f1']:.3f})",
                 fontsize=16)
    save(fig, "fig16_decision_tree_depth3.png")

    with open("reports/model_results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 200)
    print("\nBINARY\n", mb[["Type", "Accuracy", "Precision", "Recall (detection rate)",
                            "False positive rate", "F1", "ROC-AUC", "Train time (s)"]].round(4))
    print("\n8-CLASS\n", mm.round(4))
    print("\nPER-CLASS F1\n", pc.round(3))
    log("done")


if __name__ == "__main__":
    main()
