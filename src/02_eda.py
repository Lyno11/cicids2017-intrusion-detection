"""
Stage 2b - Exploratory Data Analysis for CIC-IDS2017.

Usage (from the project root, after 01_clean.py):
    python src/02_eda.py --labelled "data/raw/TrafficLabelling "

Outputs figures to figures/ and numbers to reports/eda_summary.json
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FIG = "figures"
os.makedirs(FIG, exist_ok=True)

# ---- consistent palette (validated categorical order; Benign = neutral gray) ----
FAMILY_ORDER = ["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare"]
COLORS = {"Benign": "#9a9a9a", "DoS": "#257de0", "DDoS": "#f47230", "PortScan": "#00b894",
          "BruteForce": "#f2a600", "WebAttack": "#ee7fac", "Bot": "#008a17", "Rare": "#6a4ce2"}
ATTACK, BENIGN = "#ec4647", "#257de0"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), facecolor="white")
    plt.close(fig)


def stratified_sample(df, per_class=40000, seed=42):
    """Keep every flow of small classes, cap big ones -> readable plots."""
    return pd.concat([g.sample(min(len(g), per_class), random_state=seed)
                      for _, g in df.groupby("Family")])


def main(labelled_dir):
    df = pd.read_parquet("data/processed/cicids2017_clean.parquet")
    feats = [c for c in df.columns if c not in ("Label", "Day", "Session", "Family", "is_attack")]
    out = {}

    # ---------- Fig 1: class distribution (log scale) ----------
    counts = df["Family"].value_counts().reindex(FAMILY_ORDER)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(counts))[::-1]
    ax.barh(y, counts.values, color=[COLORS[f] for f in counts.index], height=0.62)
    ax.set_xscale("log")
    ax.set_yticks(y, counts.index)
    for yi, v in zip(y, counts.values):
        ax.text(v * 1.15, yi, f"{v:,}  ({v / len(df):.2%})", va="center", fontsize=10, color=TEXT)
    ax.set_xlim(10, counts.max() * 30)
    ax.set_xlabel("Number of flows (log scale)")
    ax.set_title("Severe class imbalance: 83% benign, Rare attacks only 47 flows")
    ax.grid(axis="y", visible=False)
    save(fig, "fig01_class_distribution.png")
    out["family_counts"] = counts.to_dict()

    # ---------- Fig 2: attack share by capture session ----------
    sess_order = ["Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours",
                  "Thursday-WorkingHours-Morning-WebAttacks",
                  "Thursday-WorkingHours-Afternoon-Infilteration",
                  "Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-PortScan",
                  "Friday-WorkingHours-Afternoon-DDos"]
    nice = ["Mon", "Tue", "Wed", "Thu AM (Web)", "Thu PM (Infiltr.)", "Fri AM (Bot)",
            "Fri PM (PortScan)", "Fri PM (DDoS)"]
    ct = pd.crosstab(df["Session"], df["Family"]).reindex(sess_order)
    ct = ct[[f for f in FAMILY_ORDER if f in ct.columns]]
    share = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    left = np.zeros(len(share))
    y = np.arange(len(share))[::-1]
    for fam in share.columns:
        ax.barh(y, share[fam].values, left=left, color=COLORS[fam], height=0.62,
                edgecolor="white", linewidth=1.5, label=fam)
        left += share[fam].values
    ax.set_yticks(y, nice)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Each capture session contains a different attack type")
    ax.legend(ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=9,
              handlelength=1, columnspacing=1)
    ax.grid(axis="y", visible=False)
    save(fig, "fig02_attack_share_by_session.png")
    out["attack_share_by_session"] = (1 - share["Benign"]).round(4).to_dict()

    # ---------- Fig 3: attack timeline (labelled flows have timestamps) ----------
    if labelled_dir and os.path.isdir(labelled_dir):
        parts = []
        for f in sorted(glob.glob(os.path.join(labelled_dir, "*.csv"))):
            t = pd.read_csv(f, usecols=[" Timestamp", " Label"], encoding="latin-1",
                            dtype=str, low_memory=False)
            t.columns = ["ts", "Label"]
            parts.append(t)
        t = pd.concat(parts, ignore_index=True).dropna()
        ts = pd.to_datetime(t["ts"], dayfirst=True, format="mixed", errors="coerce")
        # Files record afternoon hours on a 12-hour clock without AM/PM (1:00 = 13:00)
        ts = ts.where(ts.dt.hour >= 8, ts + pd.Timedelta(hours=12))
        t["ts"] = ts
        t = t.dropna()
        t["attack"] = (t["Label"].str.strip() != "BENIGN").astype(int)
        t["minute"] = t["ts"].dt.floor("5min")
        per = t.groupby(["minute"]).agg(total=("attack", "size"), attacks=("attack", "sum"))
        days = ["2017-07-03", "2017-07-04", "2017-07-05", "2017-07-06", "2017-07-07"]
        names = ["Mon 3 Jul", "Tue 4 Jul", "Wed 5 Jul", "Thu 6 Jul", "Fri 7 Jul"]
        fig, axes = plt.subplots(5, 1, figsize=(11, 8), sharex=True, sharey=True)
        for ax, d, n in zip(axes, days, names):
            p = per[per.index.normalize() == pd.Timestamp(d)]
            hrs = p.index.hour + p.index.minute / 60
            ax.fill_between(hrs, p["total"], step="post", color="#cce3fd", label="All flows")
            ax.fill_between(hrs, p["attacks"], step="post", color=ATTACK, label="Attack flows")
            ax.set_ylabel(n, rotation=0, ha="right", va="center", fontsize=10)
            ax.set_yscale("symlog", linthresh=10)
            ax.grid(axis="x", visible=False)
        axes[0].legend(loc="upper right", frameon=False, fontsize=9, ncol=2)
        axes[-1].set_xlim(8.5, 17.5)
        axes[-1].set_xlabel("Hour of day (flows per 5-minute window, log scale)")
        axes[0].set_title("Attacks arrive in bursts that match the published attack schedule")
        save(fig, "fig03_attack_timeline.png")

    # ---------- Fig 4: correlation of each feature with the attack label ----------
    corr = df[feats].corrwith(df["is_attack"].astype("float32")).dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:15][::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color=[ATTACK if v > 0 else BENIGN for v in top.values],
            height=0.62)
    for i, v in enumerate(top.values):
        ax.text(v + (0.01 if v > 0 else -0.01), i, f"{v:+.2f}", va="center",
                ha="left" if v > 0 else "right", fontsize=9, color=TEXT)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlim(min(0, top.min()) - 0.05, top.max() + 0.12)
    ax.set_xlabel("Pearson correlation with is_attack (higher value = larger in attack flows)")
    ax.set_title("Top 15 features most correlated with attack traffic")
    ax.grid(axis="y", visible=False)
    save(fig, "fig04_feature_label_correlation.png")
    out["top_corr_with_attack"] = top[::-1].round(3).to_dict()

    # ---------- Fig 5: feature redundancy heatmap ----------
    s = df.sample(300_000, random_state=1)
    cm = s[feats].corr().abs()
    upper = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool))
    high_pairs = int((upper > 0.95).sum().sum())
    out["feature_pairs_abs_r_gt_0.95"] = high_pairs
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(f"{len(feats)} features (same order on both axes)")
    ax.set_title(f"Many features are redundant: {high_pairs} pairs with |r| > 0.95")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("|Pearson r|")
    save(fig, "fig05_feature_redundancy_heatmap.png")

    # ---------- Fig 6: key features by family (boxplots, log scale) ----------
    ss = stratified_sample(df)
    key = ["Flow Duration", "Packet Length Mean", "Init_Win_bytes_forward", "Flow Packets/s"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fams = [f for f in FAMILY_ORDER if f != "Rare"]
    for ax, k in zip(axes.flat, key):
        data = [np.log10(ss.loc[ss["Family"] == f, k].clip(lower=0) + 1) for f in fams]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6,
                        medianprops=dict(color=TEXT, lw=1.5))
        for patch, f in zip(bp["boxes"], fams):
            patch.set_facecolor(COLORS[f]); patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(fams) + 1), fams, rotation=30, fontsize=9)
        ax.set_title(k, fontsize=12)
        ax.set_ylabel("log10(value + 1)", fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Each attack family has a distinct traffic fingerprint", x=0.02, ha="left",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig06_key_features_by_family.png")
    med = ss.groupby("Family")[key].median().round(1)
    out["key_feature_medians"] = med.to_dict()

    # ---------- Fig 7: PCA projection (preview for unsupervised learning) ----------
    p = pd.concat([g.sample(15000, random_state=3) for _, g in df.groupby("is_attack")])
    X = StandardScaler().fit_transform(np.log1p(p[feats].clip(lower=0)))
    pca = PCA(n_components=2, random_state=0).fit(X)
    Z = pca.transform(X)
    out["pca_2d_explained_variance"] = pca.explained_variance_ratio_.round(3).tolist()
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for lab, col, name in [(0, BENIGN, "Benign"), (1, ATTACK, "Attack")]:
        m = p["is_attack"].values == lab
        ax.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.35, color=col, label=name, linewidths=0)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} of variance)")
    ax.legend(frameon=False, markerscale=3)
    ax.set_title("PCA: attacks occupy distinct regions, but overlap with benign remains")
    save(fig, "fig07_pca_projection.png")

    with open("reports/eda_summary.json", "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelled", default="data/raw/TrafficLabelling ")
    main(ap.parse_args().labelled)
