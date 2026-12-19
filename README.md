<div align="center">

# Phishing Website Detection Using Machine Learning and Explainable AI (SHAP)

**Muhammad Faisal** (BSIT51F22S019) · **Shahzaib Malik** (BSIT51F22S048)

Department of Information Technology, University of Sargodha
Supervisor: **Miss Anum Naz**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)
![XAI](https://img.shields.io/badge/XAI-SHAP-purple.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## Contents

[Abstract](#abstract) · [1. Introduction](#1-introduction) · [2. Related Work](#2-related-work) · [3. Dataset and Preprocessing](#3-dataset-and-preprocessing) · [4. Feature Selection](#4-feature-selection-and-engineering) · [5. Models](#5-models-and-training) · [6. Results](#6-results) · [7. Explainable AI](#7-explainable-ai--shap-analysis) · [8. Discussion](#8-discussion) · [9. Conclusion](#9-conclusion) · [Reproduce](#reproducing-the-results) · [Repository structure](#repository-structure) · [References](#references)

An **Overleaf / LaTeX version** of this paper is available in [`paper/overleaf/`](paper/overleaf/) (upload `overleaf_project.zip` directly to Overleaf).

## Abstract

Phishing attacks remain a challenging and evolving cybersecurity threat that targets users through deceptive websites designed to steal sensitive information such as credentials and financial details. This study evaluates supervised machine learning techniques for phishing website detection using the Kaggle Phishing Website Dataset, a ready-made collection of URL-level, domain and web-behavior features. We implemented a complete processing pipeline consisting of data cleaning, normalization/encoding, feature selection, and stratified model training. Four classifiers were benchmarked: Logistic Regression, Random Forest, Naïve Bayes, and XGBoost. Evaluation metrics include Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices and SHAP-based interpretability for the highest performing model. XGBoost delivered the best overall performance with **97.15% accuracy, 96.95% precision, 97.97% recall, 97.45% F1, and 0.9974 ROC-AUC**, substantially outperforming linear and probabilistic baselines and demonstrating strong detection capability with fewer false negatives. SHAP analysis revealed that lexical URL features, SSL certificate state, redirection patterns, and web traffic signals have the highest impact on model decisions, aligning the model's rationale with domain knowledge. The findings validate ensemble tree models combined with XAI as practical and trustworthy components for real-time phishing defense systems. Future work includes hybrid feature expansion, live deployment in browser plugins, and adversarial robustness assessment.

**Keywords:** Phishing detection, XGBoost, SHAP, Explainable AI, Random Forest, Logistic Regression, Kaggle dataset, ROC-AUC.

## 1. Introduction

Phishing uses a range of deceptive tactics where attackers impersonate trusted services to lure victims into disclosing sensitive information. Traditional blacklist and signature-based defenses frequently fail against novel or obfuscated phishing pages due to their reactive nature [1]. Consequently, machine learning (ML) approaches have become a focal point for proactive detection by learning discriminative patterns from URL syntax, host/domain metadata, and page behavior [2].

This research compares multiple supervised learning methods on the Kaggle Phishing Website Dataset [3], whose features follow the feature taxonomy of Mohammad et al. [4], to determine the most effective classifier and to provide interpretable explanations for model outputs using SHAP (SHapley Additive exPlanations) [5]. Emphasis is placed on operational relevance: high recall (minimizing false negatives) and interpretability (supporting trust and auditability) are prioritized.

## 2. Related Work

Early studies compared classical learners for phishing detection; Abu-Nimeh et al. [2] evaluated several classifiers on phishing e-mails, and Khonji et al. [1] surveyed the wider landscape of detection approaches. For URL-based detection, Ma et al. [6] showed that lexical and host-based features allow accurate classification without downloading page content, Verma and Dyer [7] studied the character-level statistics of phishing URLs, and Sahingoz et al. [8] compared seven classifiers, reporting Random Forest [9] as the strongest. Gradient-boosted ensembles such as XGBoost [10] capture the non-linear feature interactions common in URL manipulation and are therefore natural candidates for this task.

On the interpretability side, SHAP [5] assigns each feature an additive contribution to a prediction, and its tree-specific algorithm [11] makes exact attributions tractable for ensembles; LIME [12] is a popular local alternative. This work builds on these studies by benchmarking XGBoost against classical baselines and using SHAP to verify that the learned decision logic matches security domain knowledge.

## 3. Dataset and Preprocessing

### 3.1 Dataset

The dataset is the [Kaggle Phishing Website Dataset](https://www.kaggle.com/datasets/akashkr/phishing-website-dataset) by Akash Kr (11,055 samples). It contains 31 predictive features covering:

- Lexical URL attributes
- Host/domain-level metadata
- SSL certificate status
- Web-traffic indicators
- Page rank and anchor tag information

The target variable classifies websites as phishing (1) or legitimate (0). The dataset is well-structured but static, limiting real-world generalization — an important consideration for future work.

<p align="center">
  <img src="images/fig1a_dataset_sample_left.png" width="48%">
  <img src="images/fig1b_dataset_sample_right.png" width="48%">
  <br><b>Figure 1:</b> Dataset sample (first 5 rows; left and right halves of the table).
</p>

### 3.2 Preprocessing Steps

1. **Missing value treatment:** numerical fields imputed with median; categorical fields with mode.
2. **Encoding:** binary indicators preserved; nominal fields label-encoded.
3. **Scaling:** standardization applied for linear models.
4. **Data split:** stratified 80/20 train-test split to preserve class distribution.
5. **Class balance monitoring:** ensured recall remains high to minimize false negatives.

## 4. Feature Selection and Engineering

**Candidate feature set.** Initial features included 31 predictors encompassing lexical, host, and behavior signals. These features are interpretable and fast to compute, which is an advantage for real-time systems.

**Selection methods.** A combination of filter methods (correlation analysis, mutual information) and wrapper methods (recursive feature elimination [13] using a tree-based estimator, implemented with scikit-learn [14]) were applied. Final selection was corroborated by SHAP global importance from the XGBoost model so that selected features also have practical interpretability.

**Important features (used by SHAP):**

| Feature | Meaning |
|---|---|
| `URL_of_Anchor` | anchor-tag based metrics |
| `SSLfinal_State` | presence and validity of SSL |
| `web_traffic` | domain popularity |
| `Prefix_Suffix` | dash/hyphen patterns in the domain |
| `Links_in_tags` / `Links_pointing_to_page` | link structure |
| `index` / `Page_Rank` | ranking-related signals |

## 5. Models and Training

| # | Model | Notes |
|---|---|---|
| 1 | **Logistic Regression** (L2) | Linear decision boundary; L2 penalty prevents overfitting |
| 2 | **Random Forest** [9] | Ensemble of decision trees on random subsets of data and features |
| 3 | **Naïve Bayes** | Probabilistic model assuming feature independence (unrealistic for URL data) |
| 4 | **XGBoost** [10] (best) | Gradient-boosted trees that sequentially optimize residual errors and capture complex non-linear patterns |

**Hyperparameter tuning.** Grid search (or sensible defaults) was used for each model: `n_estimators`, `max_depth` and `learning_rate` for ensemble models; regularization strength for Logistic Regression. Models were trained on the stratified training set and evaluated on the held-out test set (n = 2211).

**Evaluation metrics.** Accuracy (overall correctness), Precision (reliability of phishing predictions), Recall (ability to capture phishing attempts), F1 (balance of precision and recall) and ROC-AUC [15] (ranking capability). In security, **recall is the highest priority** to avoid missing phishing URLs.

## 6. Results

### 6.1 Quantitative results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9290 | 0.9338 | 0.9391 | 0.9364 | 0.9809 |
| Random Forest | 0.9661 | 0.9676 | 0.9716 | 0.9696 | 0.9967 |
| Naïve Bayes | 0.5975 | 0.9971 | 0.2778 | 0.4346 | 0.9702 |
| **XGBoost** | **0.9715** | **0.9695** | **0.9797** | **0.9745** | **0.9974** |

*Table 1: Model performance on the test set (raw values in [`results/metrics_table1.csv`](results/metrics_table1.csv)).*

**Interpretation.**

- **Best model:** XGBoost — highest accuracy (97.15%), F1 (0.975) and ROC-AUC (0.997).
- **Recall:** XGBoost (0.980) > Random Forest (0.972) > Logistic Regression (0.939) > Naïve Bayes (0.278).
- **Precision:** Naïve Bayes reaches near-perfect precision but fails on recall; XGBoost and Random Forest have balanced precision and recall.
- **Confusion matrices:** XGBoost and RF give minimal false negatives; Naïve Bayes gives a very high number of false negatives.
- **ROC:** XGBoost shows a near-perfect AUC and is the best model.

### 6.2 Confusion matrix analysis

XGBoost and Random Forest show high true-positive and true-negative rates; XGBoost has the lowest false-negative rate (best recall), which is very significant for phishing detection. Naïve Bayes shows an extreme trade-off: near-perfect precision but extremely low recall (≈ 0.278). It labels only a small subset as phishing and misses most phishing URLs, which is unacceptable for security deployment.

<p align="center">
  <img src="images/fig2a_cm_logreg.png" width="24%">
  <img src="images/fig2b_cm_rf.png" width="24%">
  <img src="images/fig2c_cm_nb.png" width="24%">
  <img src="images/fig2d_cm_xgb.png" width="24%">
  <br><b>Figure 2:</b> Confusion matrices (Logistic Regression, Random Forest, Naïve Bayes, XGBoost).
</p>

### 6.3 ROC curve analysis

ROC curves for ensemble methods approach the top-left corner, with XGBoost slightly outperforming Random Forest (ROC-AUC ≈ 0.9974). High ROC-AUC combined with high recall indicates robust discrimination and consistent ranking of phishing probability.

<p align="center">
  <img src="images/fig3a_roc_logreg.png" width="24%">
  <img src="images/fig3b_roc_rf.png" width="24%">
  <img src="images/fig3c_roc_nb.png" width="24%">
  <img src="images/fig3d_roc_xgb.png" width="24%">
  <br><b>Figure 3:</b> ROC curves (Logistic Regression, Random Forest, Naïve Bayes, XGBoost).
</p>

## 7. Explainable AI — SHAP Analysis

**Purpose.** Explainability is required in cybersecurity for trust, compliance and analyst validation. SHAP provides both global feature importance and local (sample-level) explanations.

**Global insights.** SHAP bar and summary plots (Figures 4–5) indicate the most impactful features: `URL_of_Anchor`, `SSLfinal_State`, `web_traffic`, `Prefix_Suffix` and `Links_pointing_to_page`. The SHAP results validate that model decisions follow domain logic: missing or invalid SSL, abnormal anchor usage, low traffic and suspicious prefixes increase phishing risk.

**Dependence and interaction insights.** Dependence plots show interactions; for instance, an elevated `index` value combined with low `web_traffic` dramatically increases phishing probability. Local SHAP explanations can be produced for flagged samples to present analysts with human-readable rationales (e.g. *"Flagged because SSLfinal_State = invalid, URL contains IP, and URL length > threshold"*).

<p align="center">
  <img src="images/fig4a_shap_summary.png" width="38%">
  <img src="images/fig4d_shap_bar.png" width="55%">
  <br><b>Figure 4:</b> SHAP summary plot (global, left) and SHAP bar plot (mean |SHAP|, right).
</p>

<p align="center">
  <img src="images/fig4b_shap_dependence.png" width="60%">
  <br><b>Figure 5:</b> SHAP dependence plot (<code>index</code> vs <code>web_traffic</code>).
</p>

## 8. Discussion

**Operational considerations.**
- *Priority of recall:* missing a phishing URL (false negative) has severe consequences, so models must favor recall even at the cost of additional false positives (manageable via downstream triage).
- *Model selection:* XGBoost is recommended for deployment due to superior recall, F1 and ROC-AUC. Random Forest is a robust alternative if interpretability or inference-latency constraints exist.
- *Naïve Bayes limitations:* despite excellent precision, its low recall precludes its use as a primary detection model.

**Integration pathways.** Lightweight feature extraction enables browser extensions or gateway filters to run models in near real-time. SHAP outputs can feed analyst dashboards for human verification before blocking high-impact sites.

**Limitations.**
- *Dataset scope:* real-world deployment may encounter domain shift (new phishing techniques); regular retraining is essential.
- *Adversarial manipulation:* attackers may craft URLs to evade heuristics; future work should consider adversarial training and robust feature sets (HTML/JS behavior).

## 9. Conclusion

This research evaluated multiple supervised learning approaches for phishing website detection using the Kaggle Phishing Website Dataset and prioritized both accuracy and interpretability. XGBoost emerged as the best-performing model, achieving 97.15% accuracy, 97.97% recall, 97.45% F1-score and 0.9974 ROC-AUC. Random Forest also delivered competitive performance, whereas Naïve Bayes showed inadequate recall, proving unsuitable for operational security tasks despite high precision. SHAP explainability confirmed that the model's decisions are grounded in logical cybersecurity indicators — SSL status, anchor usage, URL lexical patterns and web-traffic metrics — which enhances trust and provides human-readable rationales for automated flags. Future directions include expanding feature sets with dynamic content analysis (HTML/JavaScript behavioral signals), continuous learning for concept drift, and strengthening models against adversarial evasion.

## Reproducing the results

```bash
git clone https://github.com/<your-username>/phishing-detection-xai.git
cd phishing-detection-xai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) download the CSV from Kaggle into data/ (see data/README.md)
# 2) run the full pipeline
python src/main.py --data data/phishing.csv --target Result
```

Outputs are written to `results/`: `metrics_table1.csv`, confusion matrices, ROC curves and SHAP summary/bar/dependence plots (300 dpi). The pipeline uses `random_state=42`; minor differences from Table 1 can occur depending on library versions and the tuning grid.

## Repository structure

```
phishing-detection-xai/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── data/                  # put the Kaggle CSV here (not committed)
├── images/                # figures used in this README
├── results/               # metrics + generated plots
├── src/
│   ├── main.py            # entry point (CLI)
│   ├── data.py            # loading + preprocessing
│   ├── models.py          # the 4 classifiers + tuning grids
│   ├── evaluate.py        # metrics, confusion matrices, ROC curves
│   └── explain.py         # SHAP analysis
└── paper/overleaf/        # LaTeX source (IEEEtran) + figures + references
```

## References

1. M. Khonji, Y. Iraqi, and A. Jones, "Phishing detection: A literature survey," *IEEE Communications Surveys & Tutorials*, vol. 15, no. 4, pp. 2091–2121, 2013.
2. S. Abu-Nimeh, D. Nappa, X. Wang, and S. Nair, "A comparison of machine learning techniques for phishing detection," in *Proc. Anti-Phishing Working Groups 2nd Annual eCrime Researchers Summit*, 2007, pp. 60–69.
3. A. Kr, "Phishing Website Dataset," Kaggle, 2024. <https://www.kaggle.com/datasets/akashkr/phishing-website-dataset>
4. R. M. Mohammad, F. Thabtah, and L. McCluskey, "Predicting phishing websites based on self-structuring neural network," *Neural Computing and Applications*, vol. 25, no. 2, pp. 443–458, 2014.
5. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.
6. J. Ma, L. K. Saul, S. Savage, and G. M. Voelker, "Beyond blacklists: Learning to detect malicious web sites from suspicious URLs," in *Proc. 15th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2009, pp. 1245–1254.
7. R. Verma and K. Dyer, "On the character of phishing URLs: Accurate and robust statistical learning classifiers," in *Proc. 5th ACM Conf. Data and Application Security and Privacy (CODASPY)*, 2015, pp. 111–122.
8. O. K. Sahingoz, E. Buber, O. Demir, and B. Diri, "Machine learning based phishing detection from URLs," *Expert Systems with Applications*, vol. 117, pp. 345–357, 2019.
9. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
10. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.
11. S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020.
12. M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 1135–1144.
13. I. Guyon, J. Weston, S. Barnhill, and V. Vapnik, "Gene selection for cancer classification using support vector machines," *Machine Learning*, vol. 46, no. 1–3, pp. 389–422, 2002.
14. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
15. T. Fawcett, "An introduction to ROC analysis," *Pattern Recognition Letters*, vol. 27, no. 8, pp. 861–874, 2006.

## Acknowledgements

We thank our supervisor **Miss Anum Naz** for guidance and the Kaggle community for providing the dataset.

## License

Code is released under the [MIT License](LICENSE).
