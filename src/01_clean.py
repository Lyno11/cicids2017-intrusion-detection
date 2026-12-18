"""
Stage 2a - Data cleaning for CIC-IDS2017 (MachineLearningCVE CSVs).

Usage (from the project root):
    python src/01_clean.py --raw data/raw/MachineLearningCVE

Outputs:
    data/processed/cicids2017_clean.parquet   cleaned full dataset (float32)
    reports/cleaning_log.json                 every number reported in the deck/report
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# Map the 15 raw labels to 7 attack families + Benign
FAMILY_MAP = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot",
    "Infiltration": "Rare", "Heartbleed": "Rare",
}


def day_from_filename(path: str) -> str:
    name = os.path.basename(path)
    return name.split("-")[0].capitalize()


def main(raw_dir: str, out_dir: str = "data/processed", report_dir: str = "reports"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    log = {}

    frames = []
    for f in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))):
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()                      # issue 1: leading spaces
        num_cols = df.columns.drop("Label")
        df[num_cols] = df[num_cols].astype("float32")            # halves memory
        df["Day"] = day_from_filename(f)
        df["Session"] = os.path.basename(f).replace(".pcap_ISCX.csv", "")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    del frames
    log["raw_rows"] = int(len(df))
    log["raw_columns"] = int(df.shape[1] - 3)  # minus Label, Day, Session

    # issue 2: broken en-dash in Web Attack labels ("Web Attack \x96 XSS")
    df["Label"] = (df["Label"].str.replace(r"Web Attack.*?(Brute Force|XSS|Sql Injection)",
                                           r"Web Attack - \1", regex=True)
                               .str.strip())
    log["raw_label_counts"] = df["Label"].value_counts().to_dict()

    # issue 3: duplicated column
    dup_cols = [c for c in df.columns if c.endswith(".1")]
    same = {c: bool((df[c] == df[c.replace(".1", "")]).all()) for c in dup_cols}
    df = df.drop(columns=dup_cols)
    log["duplicate_columns_dropped"] = same

    feat = df.columns.drop(["Label", "Day", "Session"])

    # issue 4: Infinity / NaN
    arr = df[feat].to_numpy()
    inf_counts = pd.Series(np.isinf(arr).sum(axis=0), index=feat)
    nan_counts = pd.Series(np.isnan(arr).sum(axis=0), index=feat)
    log["inf_by_column"] = {k: int(v) for k, v in inf_counts[inf_counts > 0].items()}
    log["nan_by_column"] = {k: int(v) for k, v in nan_counts[nan_counts > 0].items()}
    df[feat] = df[feat].replace([np.inf, -np.inf], np.nan)
    bad = df[feat].isna().any(axis=1)
    log["rows_with_inf_or_nan"] = int(bad.sum())
    log["rows_with_inf_or_nan_by_label"] = df.loc[bad, "Label"].value_counts().to_dict()
    df = df[~bad]

    # issue 5: negative values in fields that cannot be negative (CICFlowMeter bug)
    neg = (df[feat] < 0).sum()
    log["negative_values_by_column"] = {k: int(v) for k, v in neg[neg > 0].items()}
    # We keep them (they appear in Init_Win_bytes = -1 meaning "not observed"),
    # but clip duration/IAT negatives to 0 since time cannot be negative.
    time_cols = [c for c in feat if ("Duration" in c or "IAT" in c)]
    df[time_cols] = df[time_cols].clip(lower=0)

    # issue 6: exact duplicate flows
    before = len(df)
    df = df.drop_duplicates(subset=list(feat) + ["Label"])
    log["duplicate_rows_dropped"] = int(before - len(df))

    # issue 7: constant (zero-variance) columns carry no information
    const = [c for c in feat if df[c].nunique() <= 1]
    df = df.drop(columns=const)
    log["constant_columns_dropped"] = const

    df["Family"] = df["Label"].map(FAMILY_MAP)
    assert df["Family"].notna().all(), df.loc[df["Family"].isna(), "Label"].unique()
    df["is_attack"] = (df["Family"] != "Benign").astype("int8")

    log["clean_rows"] = int(len(df))
    log["clean_features"] = int(df.shape[1] - 5)
    log["clean_label_counts"] = df["Label"].value_counts().to_dict()
    log["clean_family_counts"] = df["Family"].value_counts().to_dict()
    log["attack_share"] = float(df["is_attack"].mean())

    df.reset_index(drop=True).to_parquet(os.path.join(out_dir, "cicids2017_clean.parquet"))
    with open(os.path.join(report_dir, "cleaning_log.json"), "w") as fh:
        json.dump(log, fh, indent=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/MachineLearningCVE")
    a = ap.parse_args()
    main(a.raw)
