# Network Intrusion Detection on CIC-IDS2017

**CS675 Intro to Data Science, Pace University (Seidenberg School of CSIS)**
ELY (Lyno Takudzwa Chihwehwete) & Claude

Can flow-level network statistics (no packet payloads, no IP addresses) tell malicious traffic from
benign traffic, and identify which kind of attack it is? This project compares **supervised** and
**unsupervised** machine learning on 2.5 million labelled network flows from the CIC-IDS2017
benchmark, and ships an interactive **Streamlit dashboard**.

🔗 **Live dashboard:** _add your Streamlit Community Cloud link here_

## Results (held-out test set: 749,394 flows, real 83% benign mix)

| Model | Type | Detection rate | False-positive rate | F1 | ROC-AUC | 8-class macro-F1 |
|---|---|---|---|---|---|---|
| Baseline (always "benign") | Supervised | 0.000 | 0.000 | 0.000 | 0.500 | 0.113 |
| Logistic Regression | Supervised | 0.951 | 0.0121 | 0.946 | 0.996 | 0.862 |
| Decision Tree | Supervised | 0.998 | 0.0012 | 0.996 | 0.999 | 0.946 |
| **Random Forest** | Supervised | **0.996** | **0.0009** | **0.996** | **1.000** | **0.951** |
| Gradient Boosting | Supervised | 0.999 | 0.0010 | 0.997 | 1.000 | 0.826 |
| K-Means (K=12) | Unsupervised | 0.778 | 0.0582 | 0.755 | 0.948 | 0.377 |
| Isolation Forest | Unsupervised | 0.626 | 0.0510 | 0.668 | 0.948 | - |

**Key findings**
- Accuracy is misleading here: the baseline is 83% accurate yet detects nothing.
- Supervised tree ensembles detect 99.6% of attacks with fewer than 1 false alarm per 1,000 benign flows.
- Unsupervised models need no labels and still catch high-volume attacks (DoS, DDoS), but miss
  attacks that imitate normal sessions (brute force, web attacks): *anomalous ≠ malicious*.

## Repository layout

```
src/01_clean.py        data cleaning  -> data/processed/cicids2017_clean.parquet, reports/cleaning_log.json
src/02_eda.py          exploratory analysis -> figures/fig01-07, reports/eda_summary.json
src/03_models.py       baseline, supervised, unsupervised models -> models/, reports/, figures/fig08-16
streamlit_app.py       interactive dashboard (reads models/, reports/, figures/ only)
requirements.txt       pinned versions (scikit-learn must match the version used to train the models)
```

## Reproduce

1. Download CIC-IDS2017 (`MachineLearningCSV.zip` and `GeneratedLabelledFlows.zip`) from the
   [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) and extract
   both into `data/raw/`.
2. Run:

```bash
pip install -r requirements.txt
python src/01_clean.py --raw data/raw/MachineLearningCVE
python src/02_eda.py --labelled data/raw/TrafficLabelling
python src/03_models.py            # ~10 minutes on a laptop
streamlit run streamlit_app.py
```

## Data source

I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection
Dataset and Intrusion Traffic Characterization", *4th International Conference on Information
Systems Security and Privacy (ICISSP)*, 2018.
