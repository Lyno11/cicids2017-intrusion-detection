"""
CIC-IDS2017 Intrusion Detection Dashboard (CS675 final project)

Run locally (from the project root, after src/03_models.py):
    streamlit run streamlit_app.py

Deploy: push this repo to GitHub -> share.streamlit.io -> New app -> main file: streamlit_app.py
The app only needs reports/, models/ and figures/ (no raw data).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
REP, MOD, FIG = ROOT / "reports", ROOT / "models", ROOT / "figures"

FAMILY_ORDER = ["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Rare"]
FAMILY_COLORS = {"Benign": "#9a9a9a", "DoS": "#257de0", "DDoS": "#f47230", "PortScan": "#00b894",
                 "BruteForce": "#f2a600", "WebAttack": "#ee7fac", "Bot": "#008a17", "Rare": "#6a4ce2"}
MODEL_COLORS = {"Baseline (majority)": "#9a9a9a", "Logistic Regression": "#257de0",
                "Decision Tree": "#f47230", "Random Forest": "#00b894",
                "Gradient Boosting": "#f2a600", "K-Means": "#ee7fac", "Isolation Forest": "#6a4ce2"}
FAMILY_INFO = {
    "Benign": "Normal user activity (web, email, FTP, SSH) from 25 simulated users.",
    "DoS": "Denial of Service from one attacker: Hulk, GoldenEye, slowloris, Slowhttptest (Wed).",
    "DDoS": "Distributed DoS with LOIC from three Windows 8.1 machines (Fri PM).",
    "PortScan": "Nmap scans of the victim web server, many scan types (Fri PM).",
    "BruteForce": "Password guessing with Patator against FTP and SSH (Tue).",
    "WebAttack": "Web login brute force, XSS and SQL injection on DVWA (Thu AM).",
    "Bot": "ARES botnet command-and-control traffic (Fri AM).",
    "Rare": "Infiltration (Metasploit / Dropbox payload) and Heartbleed - only 47 flows.",
}

st.set_page_config(page_title="Network Intrusion Detection - CIC-IDS2017", page_icon="🛡️",
                   layout="wide")


# ------------------------------------------------------------------ loaders
@st.cache_data
def load_tables():
    t = {
        "binary": pd.read_csv(REP / "metrics_binary.csv", index_col=0),
        "multi": pd.read_csv(REP / "metrics_multiclass.csv", index_col=0),
        "per_class": pd.read_csv(REP / "per_class_f1.csv", index_col=0),
        "roc": pd.read_csv(REP / "roc_points.csv"),
        "imp": pd.read_csv(REP / "feature_importance_multiclass.csv", index_col=0).iloc[:, 0],
    }
    for name in ("model_results", "cleaning_log", "eda_summary"):
        with open(REP / f"{name}.json") as fh:
            t[name] = json.load(fh)
    return t


def log1p_clip(X):
    """Must match src/03_models.py: the saved K-Means / Isolation Forest pipelines call it."""
    return np.log1p(np.clip(X, 0, None))


# The pipelines were pickled while 03_models.py ran as __main__, so pickle looks for
# __main__.log1p_clip. Register it there before loading (no retraining needed).
import sys  # noqa: E402
sys.modules["__main__"].log1p_clip = log1p_clip


@st.cache_resource
def load_models():
    return {
        "rf_bin": joblib.load(MOD / "rf_binary.joblib"),
        "rf_multi": joblib.load(MOD / "rf_multiclass.joblib"),
        "iso": joblib.load(MOD / "isolation_forest.joblib"),
        "km": joblib.load(MOD / "kmeans.joblib"),
    }


@st.cache_data
def load_demo():
    return pd.read_parquet(MOD / "demo_flows.parquet").reset_index(drop=True)


def predict_all(X: pd.DataFrame, m, iso_threshold=None):
    """Run the four deployed models on a feature frame (columns = training features)."""
    feats = m["rf_bin"]["features"]
    A = X[feats].to_numpy(dtype="float32")
    out = pd.DataFrame(index=X.index)
    out["RF: attack probability"] = m["rf_bin"]["model"].predict_proba(A)[:, 1]
    out["RF: binary"] = np.where(out["RF: attack probability"] >= 0.5, "Attack", "Benign")
    out["RF: attack family"] = m["rf_multi"]["model"].predict(A)
    Z = m["iso"]["prep"].transform(A)
    score = -m["iso"]["model"].score_samples(Z)
    thr = m["iso"]["threshold"] if iso_threshold is None else iso_threshold
    out["IsoForest: anomaly score"] = score
    out["IsoForest"] = np.where(score > thr, "Attack", "Benign")
    c = m["km"]["model"].predict(m["km"]["prep"].transform(A))
    out["K-Means: cluster"] = c
    out["K-Means: cluster name"] = [m["km"]["cluster_family"][int(k)] for k in c]
    out["K-Means"] = np.where([m["km"]["cluster_attack_rate"][int(k)] > 0.5 for k in c],
                              "Attack", "Benign")
    return out


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


T = load_tables()
mb, mm, pc = T["binary"], T["multi"], T["per_class"]
clean, eda, res = T["cleaning_log"], T["eda_summary"], T["model_results"]

# ------------------------------------------------------------------ header
st.title("🛡️ Network Intrusion Detection on CIC-IDS2017")
st.caption("Introduction to Data Science")

tab_over, tab_cmp, tab_live, tab_err, tab_about = st.tabs(
    ["📊 Overview", "⚖️ Model comparison", "🔍 Live detection", "🧪 Error analysis", "ℹ️ About"])

# ================================================================== OVERVIEW
with tab_over:
    rf = mb.loc["Random Forest"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Flows analysed (clean)", f"{clean['clean_rows']:,}",
              f"-{clean['raw_rows'] - clean['clean_rows']:,} removed in cleaning", delta_color="off", delta_arrow="off")
    c2.metric("Attack share", pct(clean["attack_share"], 1), "7 attack families", delta_color="off", delta_arrow="off")
    c3.metric("Best model detection rate", pct(rf["Recall (detection rate)"]), "Random Forest",
              delta_color="off", delta_arrow="off")
    c4.metric("False-positive rate", pct(rf["False positive rate"]),
              f"{int(rf['FP']):,} of {int(rf['FP'] + rf['TN']):,} benign flows", delta_color="off", delta_arrow="off")
    c5.metric("8-class macro-F1", f"{mm.loc['Random Forest', 'Macro F1']:.3f}",
              f"baseline {mm.loc['Baseline (majority)', 'Macro F1']:.3f}", delta_color="off", delta_arrow="off")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Class distribution after cleaning")
        fc = pd.Series(clean["clean_family_counts"]).reindex(FAMILY_ORDER)
        fig = go.Figure(go.Bar(
            x=fc.values, y=fc.index, orientation="h",
            marker_color=[FAMILY_COLORS[f] for f in fc.index],
            text=[f"{v:,} ({v / fc.sum():.2%})" for v in fc.values], textposition="outside",
            hovertemplate="%{y}: %{x:,} flows<extra></extra>"))
        fig.update_layout(xaxis_type="log", xaxis_title="Flows (log scale)", xaxis_range=[1, 7.6],
                          yaxis=dict(autorange="reversed"), height=380,
                          margin=dict(l=10, r=10, t=10, b=10), template="plotly_white")
        st.plotly_chart(fig, width="stretch")
        st.caption("83% of traffic is benign and the Rare class has only 47 flows, so accuracy "
                   "alone is misleading: a model that always says 'benign' is 83% accurate.")
    with right:
        st.subheader("What each attack family is")
        fam = st.selectbox("Traffic class", FAMILY_ORDER, index=1)
        st.info(f"**{fam}** - {FAMILY_INFO[fam]}  \n"
                f"Flows after cleaning: **{clean['clean_family_counts'][fam]:,}**")
        med = pd.DataFrame(eda["key_feature_medians"]).reindex(FAMILY_ORDER)
        st.markdown("**Median value of key features**")
        st.dataframe(med.style.format("{:,.1f}").highlight_max(axis=0, color="#cce3fd"),
                     width="stretch")

    st.subheader("Data cleaning pipeline")
    steps = pd.DataFrame([
        ["Strip spaces from column names", "78 columns", "-"],
        ["Repair broken character in Web Attack labels", "3 labels", "-"],
        ["Drop duplicated column (Fwd Header Length.1)", "1 column", "-"],
        ["Remove rows with Infinity / NaN", "Flow Bytes/s, Flow Packets/s",
         f"-{clean['rows_with_inf_or_nan']:,} rows"],
        ["Clip negative durations / IATs to 0", "time columns", "values fixed"],
        ["Drop exact duplicate flows", "all features", f"-{clean['duplicate_rows_dropped']:,} rows"],
        ["Drop constant columns", ", ".join(clean["constant_columns_dropped"][:3]) + ", ...",
         f"-{len(clean['constant_columns_dropped'])} columns"],
        ["Group 15 labels into 8 classes", "Label -> Family", "8 classes"],
    ], columns=["Step", "Applies to", "Effect"])
    st.dataframe(steps, hide_index=True, width="stretch")

    st.subheader("Exploratory analysis")
    e1, e2 = st.columns(2)
    for col, f, cap in [(e1, "fig03_attack_timeline.png", "Attack bursts match the published schedule"),
                        (e2, "fig06_key_features_by_family.png", "Each family has a distinct fingerprint")]:
        if (FIG / f).exists():
            col.image(str(FIG / f), caption=cap, width="stretch")

# ================================================================== MODEL COMPARISON
with tab_cmp:
    st.subheader("Supervised vs unsupervised - same 749,394-flow held-out test set")
    a, b, c = st.columns([1, 1.4, 1.4])
    task = a.radio("Task", ["Binary (benign vs attack)", "8-class (attack family)"])
    types = b.multiselect("Model type", ["Supervised", "Unsupervised"],
                          default=["Supervised", "Unsupervised"])
    if task.startswith("Binary"):
        table = mb[mb["Type"].isin(types)]
        metric_opts = ["F1", "Recall (detection rate)", "False positive rate", "Precision",
                       "ROC-AUC", "Accuracy"]
    else:
        table = mm.copy()
        table["Type"] = np.where(table.index == "K-Means", "Unsupervised", "Supervised")
        table = table[table["Type"].isin(types)]
        metric_opts = ["Macro F1", "Weighted F1", "Macro recall", "Accuracy"]
    metric = c.selectbox("Metric", metric_opts)
    lower_better = metric == "False positive rate"

    plot_df = table.reset_index().sort_values(metric, ascending=lower_better)
    fig = px.bar(plot_df, x=metric, y="Model", orientation="h", color="Model",
                 color_discrete_map=MODEL_COLORS, text=plot_df[metric].map(lambda v: f"{v:.4f}"),
                 hover_data={"Type": True, metric: ":.4f", "Model": False})
    fig.update_layout(showlegend=False, height=60 + 52 * len(plot_df), template="plotly_white",
                      yaxis=dict(autorange="reversed", title=""),
                      margin=dict(l=10, r=10, t=10, b=10))
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, width="stretch")
    if lower_better:
        st.caption("Lower is better. The baseline has 0 false positives only because it never "
                   "predicts 'attack' at all.")

    cols = (["Type", "Accuracy", "Precision", "Recall (detection rate)", "False positive rate",
             "F1", "ROC-AUC", "Train time (s)"] if task.startswith("Binary")
            else ["Type", "Accuracy", "Macro F1", "Weighted F1", "Macro recall", "Train time (s)"])
    num = [x for x in cols if x != "Type"]
    st.dataframe(table[cols].astype({k: float for k in num}).style
                 .format({k: "{:.4f}" for k in num if k != "Train time (s)"} |
                         {"Train time (s)": "{:.1f}"}, na_rep="-")
                 .highlight_max(subset=[x for x in num if x not in ("False positive rate", "Train time (s)")],
                                color="#cce3fd"),
                 width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**ROC curves** (binary task)")
        roc = T["roc"][T["roc"]["Model"].isin(table.index)] if task.startswith("Binary") else T["roc"]
        log_x = st.toggle("Log-scale false-positive axis", value=True)
        fig = go.Figure()
        for name, g in roc.groupby("Model", sort=False):
            auc = mb.loc[name, "ROC-AUC"]
            fig.add_trace(go.Scatter(
                x=g["FPR"].clip(lower=1e-5) if log_x else g["FPR"], y=g["TPR"], mode="lines",
                name=f"{name} (AUC {auc:.3f})", line=dict(color=MODEL_COLORS[name], width=2,
                dash="solid" if mb.loc[name, "Type"] == "Supervised" else "dash"),
                hovertemplate="FPR %{x:.4f}<br>TPR %{y:.4f}<extra>" + name + "</extra>"))
        fig.update_layout(xaxis_title="False-positive rate", yaxis_title="Detection rate",
                          xaxis_type="log" if log_x else "linear", height=430,
                          template="plotly_white", legend=dict(y=0.02, x=0.98, xanchor="right",
                                                               yanchor="bottom"),
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**F1 per traffic class** (8-class task)")
        order = [m for m in ["Random Forest", "Decision Tree", "Logistic Regression",
                             "Gradient Boosting", "K-Means", "Baseline (majority)"] if m in pc.index]
        P = pc.loc[order, FAMILY_ORDER]
        fig = px.imshow(P, text_auto=".2f", color_continuous_scale="Blues", zmin=0, zmax=1,
                        aspect="auto")
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10),
                          coloraxis_colorbar=dict(title="F1"))
        st.plotly_chart(fig, width="stretch")

    st.success(
        f"**Takeaway.** Supervised tree models detect "
        f"{pct(mb.loc['Random Forest', 'Recall (detection rate)'])} of attacks at a "
        f"{pct(mb.loc['Random Forest', 'False positive rate'])} false-positive rate. Unsupervised "
        f"models need no labels but trade accuracy for it: K-Means reaches F1 "
        f"{mb.loc['K-Means', 'F1']:.3f} and Isolation Forest {mb.loc['Isolation Forest', 'F1']:.3f}, "
        f"because low-volume attacks (BruteForce, WebAttack) look like normal traffic.")

# ================================================================== LIVE DETECTION
with tab_live:
    st.subheader("Run the trained models on network flows")
    st.caption("Demo flows come from the held-out test set - the models never saw them in training.")
    models = load_models()
    demo = load_demo()

    mode = st.radio("Input", ["Pick a demo flow", "Score a batch of demo flows",
                              "Upload a CICFlowMeter CSV"], horizontal=True)

    if mode == "Pick a demo flow":
        a, b = st.columns([1, 3])
        fam = a.selectbox("True class of the flow", FAMILY_ORDER, index=4)
        pool = demo[demo["Family"] == fam]
        if "flow_i" not in st.session_state or st.session_state.get("flow_fam") != fam:
            st.session_state.flow_i, st.session_state.flow_fam = 0, fam
        if a.button("🎲 Another flow"):
            st.session_state.flow_i = int(np.random.randint(len(pool)))
        row = pool.iloc[[st.session_state.flow_i % len(pool)]]
        p = predict_all(row, models).iloc[0]
        a.markdown(f"**True label:** {row['Label'].iloc[0]}")
        k1, k2, k3, k4 = b.columns(4)
        truth_attack = fam != "Benign"

        def verdict(pred_attack):
            return "✅ correct" if pred_attack == truth_attack else "❌ wrong"

        k1.metric("Random Forest", p["RF: binary"], f"{p['RF: attack probability']:.1%} attack prob.",
                  delta_color="off", delta_arrow="off")
        k1.caption(verdict(p["RF: binary"] == "Attack"))
        k2.metric("RF attack family", p["RF: attack family"],
                  "✅ correct" if p["RF: attack family"] == fam else "❌ wrong", delta_color="off", delta_arrow="off")
        k3.metric("Isolation Forest", p["IsoForest"], f"score {p['IsoForest: anomaly score']:.3f}",
                  delta_color="off", delta_arrow="off")
        k3.caption(verdict(p["IsoForest"] == "Attack"))
        k4.metric("K-Means", p["K-Means"], f"cluster {p['K-Means: cluster']} ({p['K-Means: cluster name']})",
                  delta_color="off", delta_arrow="off")
        k4.caption(verdict(p["K-Means"] == "Attack"))
        feats = models["rf_bin"]["features"]
        top = T["imp"].index[:12]
        b.markdown("**This flow's 12 most important features** (by Random Forest importance)")
        b.dataframe(row[list(top)].T.rename(columns=lambda _: "value").style.format("{:,.2f}"),
                    width="stretch")

    elif mode == "Score a batch of demo flows":
        a, b = st.columns([1, 3])
        fams = a.multiselect("Classes to include", FAMILY_ORDER, default=FAMILY_ORDER)
        thr0 = float(models["iso"]["threshold"])
        thr = a.slider("Isolation Forest threshold", 0.35, 0.80, thr0, 0.005,
                       help="Flows scoring above this are flagged. Default = 95th percentile of "
                            "benign training scores. Lower it to catch more attacks at the cost "
                            "of more false alarms.")
        batch = demo[demo["Family"].isin(fams)]
        if batch.empty:
            st.warning("Select at least one class.")
        else:
            p = predict_all(batch, models, iso_threshold=thr)
            truth = np.where(batch["is_attack"] == 1, "Attack", "Benign")
            rows = []
            for name, col in [("Random Forest", "RF: binary"), ("Isolation Forest", "IsoForest"),
                              ("K-Means", "K-Means")]:
                pred = p[col].to_numpy()
                atk, ben = truth == "Attack", truth == "Benign"
                rows.append({"Model": name,
                             "Detection rate": (pred[atk] == "Attack").mean() if atk.any() else np.nan,
                             "False-positive rate": (pred[ben] == "Attack").mean() if ben.any() else np.nan,
                             "Accuracy": (pred == truth).mean()})
            summary = pd.DataFrame(rows).set_index("Model")
            b.dataframe(summary.style.format("{:.1%}", na_rep="-"), width="stretch")
            per = pd.DataFrame({"Family": batch["Family"].values,
                                "Random Forest": p["RF: binary"].values == "Attack",
                                "Isolation Forest": p["IsoForest"].values == "Attack",
                                "K-Means": p["K-Means"].values == "Attack"})
            flag = per.groupby("Family").mean().reindex([f for f in FAMILY_ORDER if f in fams])
            long = flag.reset_index().melt(id_vars="Family", var_name="Model", value_name="Flagged")
            fig = px.bar(long, x="Family", y="Flagged", color="Model", barmode="group",
                         color_discrete_map=MODEL_COLORS,
                         hover_data={"Flagged": ":.1%"})
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Share flagged as attack",
                              height=400, template="plotly_white",
                              margin=dict(l=10, r=10, t=10, b=10))
            b.plotly_chart(fig, width="stretch")
            b.caption(f"{len(batch):,} flows. For Benign, the bar is the false-positive rate; for "
                      "every other class it is the detection rate. Drag the threshold to see the "
                      "unsupervised trade-off.")

    else:
        st.markdown("Upload a CSV with the CICFlowMeter feature columns (e.g. a slice of any "
                    "CIC-IDS2017 file). A `Label` column is optional and used only for scoring.")
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            df = pd.read_csv(up, encoding="latin-1", low_memory=False, nrows=50_000)
            df.columns = df.columns.str.strip()
            feats = models["rf_bin"]["features"]
            missing = [f for f in feats if f not in df.columns]
            if missing:
                st.error(f"{len(missing)} required columns missing, e.g. {missing[:5]}")
            else:
                X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                ok = X.notna().all(axis=1)
                p = predict_all(X[ok], models)
                outp = pd.concat([df.loc[ok, ["Label"]] if "Label" in df else pd.DataFrame(index=X[ok].index),
                                  p[["RF: binary", "RF: attack family", "RF: attack probability",
                                     "IsoForest", "K-Means"]]], axis=1)
                st.write(f"Scored **{ok.sum():,}** flows ({(~ok).sum():,} skipped for Inf/NaN).")
                st.dataframe(outp.head(500), width="stretch")
                st.bar_chart(outp["RF: attack family"].value_counts())
                st.download_button("Download predictions", outp.to_csv(index=False),
                                   "predictions.csv", "text/csv")

# ================================================================== ERROR ANALYSIS
with tab_err:
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Confusion matrix (8 classes, test set)")
        cms = res["confusion_multiclass"]
        name = st.selectbox("Model", list(cms.keys()), index=list(cms.keys()).index("Random Forest"))
        cm = np.array(cms[name])
        norm = st.toggle("Normalise rows (recall per class)", value=True)
        Z = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if norm else cm
        fig = go.Figure(go.Heatmap(
            z=Z, x=FAMILY_ORDER, y=FAMILY_ORDER, colorscale="Blues", zmin=0,
            zmax=1 if norm else None, customdata=cm,
            text=[[f"{v:.2f}" if norm else f"{int(v):,}" for v in r] for r in Z],
            texttemplate="%{text}",
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{customdata:,} flows<extra></extra>"))
        fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual",
                          yaxis=dict(autorange="reversed"), height=520, template="plotly_white",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("What the Random Forest relies on")
        n = st.slider("Top features", 5, 30, 15)
        imp = T["imp"].head(n)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#00b894",
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_layout(height=520, template="plotly_white", xaxis_title="Importance",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Unsupervised models: what they find without labels")
    u1, u2 = st.columns(2)
    with u1:
        km = res["kmeans"]
        ct = pd.DataFrame(km["test_crosstab"]).fillna(0)
        ct.index = ct.index.astype(int)
        ct = ct.sort_index().reindex(columns=FAMILY_ORDER, fill_value=0)
        ctn = ct.div(ct.sum(axis=1), axis=0)
        labels = [f"C{c} → {km['cluster_majority_family'][str(c)]}" for c in ct.index]
        fig = go.Figure(go.Heatmap(
            z=ctn.values, x=FAMILY_ORDER, y=labels, colorscale="Blues", zmin=0, zmax=1,
            customdata=ct.values, hovertemplate="%{y}<br>%{x}: %{customdata:,} flows<extra></extra>"))
        fig.update_layout(title=f"K-Means K={km['K']} clusters vs true class (purity "
                                f"{km['purity_test']:.1%})", height=470, template="plotly_white",
                          yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with u2:
        fr = pd.Series(res["isolation_forest"]["flag_rate_by_family"]).reindex(FAMILY_ORDER)
        fig = go.Figure(go.Bar(x=fr.values, y=fr.index, orientation="h",
                               marker_color=[FAMILY_COLORS[f] for f in fr.index],
                               text=[f"{v:.1%}" for v in fr.values], textposition="outside",
                               hovertemplate="%{y}: %{x:.1%} flagged<extra></extra>"))
        fig.update_layout(title="Isolation Forest (trained on benign only): share flagged",
                          xaxis_tickformat=".0%", xaxis_range=[0, 1.1], height=470,
                          yaxis=dict(autorange="reversed"), template="plotly_white",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    st.info("**Anomalous is not the same as malicious.** High-volume attacks (DoS, DDoS) and the rare "
            "exploits look unusual and are caught without labels. Password guessing and web attacks "
            "imitate normal sessions, so only supervised models (which learn from labelled examples) "
            "catch them.")

# ================================================================== ABOUT
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Problem.** Can flow-level statistics (no payloads, no IP addresses) distinguish malicious from
benign network traffic, and identify the attack family?

**Data.** CIC-IDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick):
5 days of traffic, 3-7 July 2017, {clean['raw_rows']:,} flows and 78 CICFlowMeter features.
After cleaning: **{clean['clean_rows']:,} flows x {clean['clean_features']} features**.

**Method.**
- 70/30 stratified split; test set keeps the real 83% benign mix ({res['split']['test_rows']:,} flows).
- Models trained on a {res['split']['fit_sample_rows']:,}-row stratified sample (all small-class rows kept).
- Supervised: majority-class baseline, Logistic Regression, Decision Tree, Random Forest,
  Histogram Gradient Boosting.
- Unsupervised: K-Means (K = {res['kmeans']['K']}, chosen by elbow + silhouette), Isolation Forest
  trained on benign traffic only.
- Metrics: detection rate (recall), false-positive rate, precision, F1, macro-F1, ROC-AUC.

**Tools.** Python, pandas, NumPy, PyArrow, scikit-learn, Matplotlib, Plotly, Streamlit.

**Reference.** I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion
Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
""")
