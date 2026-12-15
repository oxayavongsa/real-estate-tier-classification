<div align="center">

# 🏘️ Real Estate Pricing Tier Classification

**Classifying 1.38M U.S. home listings into pricing tiers with six ML models, from Logistic Regression to a Keras MLP.**

<a href="https://youtu.be/emlKCF9z5Bo"><img src="https://img.youtube.com/vi/emlKCF9z5Bo/hqdefault.jpg" width="480" alt="Watch the presentation on YouTube"></a>

**[🎥 Watch the presentation on YouTube](https://youtu.be/emlKCF9z5Bo)**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Course](https://img.shields.io/badge/USD%20MS--AAI-AAI--501%20Final%20Project-002868)
[![Video](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/emlKCF9z5Bo)

</div>

## Overview
Home prices depend on location, size, and market conditions, which makes it hard for buyers and sellers to judge where a property really sits. This project turns the question into a **multi-class classification problem**: given beds, baths, lot size, living area, city, and state, predict which pricing tier a listing belongs to.

| Tier | Price range |
|---|---|
| Starter Homes (Tier 1) | ≤ $300,000 |
| Family-Friendly Homes (Tier 2) | $300,001 – $500,000 |
| Executive Properties (Tier 3) | $500,001 – $1,000,000 |
| Luxury Estates (Tier 4) | > $1,000,000 |

After IQR outlier removal, the modeling set held **1,382,006 listings** across Tiers 1–3 (Tier 4 fell outside the price fences), split 80/20 into 1,105,604 train / 276,402 test rows.

## 📊 Key Results
From the outputs of `Final-Team-4-Real-Estate-Complete 3.ipynb` (test set, n = 276,402):

| Model | Accuracy | Macro F1 | AUC-ROC (OvR) |
|---|---|---|---|
| **Random Forest** | **0.760** | **0.72** | **0.894** |
| K-Nearest Neighbors (k=5) | 0.702 | 0.66 | n/a |
| Gradient Boosting | 0.682 | 0.62 | n/a |
| Naive Bayes | 0.600 | 0.49 | 0.716 |
| Logistic Regression | 0.578 | 0.45 | n/a |
| Deep Learning (MLP) | 0.656 (val) | n/a | n/a |

- **Random Forest was the best model**, reaching 0.85 F1 on Starter Homes, the largest class.
- Mid-market Family-Friendly homes were the hardest tier to separate (best F1 0.63), as expected for a band that overlaps both neighbors.
- `bath` (r = 0.40), `house_size` (0.33), and `bed` (0.22) had the strongest correlation with price. Chi-square tests confirmed every feature was significantly associated with tier.

## 🔧 Approach
```mermaid
flowchart LR
  A[Kaggle USA Real Estate<br/>2.2M listings] --> B[Clean<br/>drop IDs, median impute,<br/>US states only, dedupe]
  B --> C[Define pricing tiers]
  C --> D[IQR outlier removal]
  D --> E[EDA + chi-square<br/>+ correlation]
  E --> F[Label-encode city/state<br/>80/20 split]
  F --> G[RF · GBM · KNN · LR · NB · MLP]
  G --> H[Accuracy · F1 · AUC-ROC]
```

## 🗂️ Dataset
**USA Real Estate Dataset** by Ahmed Shahriar Sakib ([Kaggle](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset/data?select=realtor-data.zip.csv)), scraped from [Realtor.com](https://www.realtor.com/). Fields include price, bed, bath, acre_lot, house_size, city, state, and zip code. The data is not stored in this repo. The notebook downloads it with the Kaggle API.

## 🧰 Tech Stack
Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · XGBoost · SciPy · Matplotlib · Seaborn · Kaggle API

## 📁 Repository Structure
```
real-estate-tier-classification/
├── Final-Team-4-Real-Estate-Complete 3.ipynb   # full pipeline: data → EDA → 6 models
├── README.md
├── License
└── .gitignore
```

## ▶️ How to Run
1. Create a Kaggle API token (Kaggle → Settings → *Create New Token*) and place `kaggle.json` in `~/.kaggle/`.
2. Install and launch:
```bash
git clone https://github.com/oxayavongsa/real-estate-tier-classification.git
cd real-estate-tier-classification
pip install kaggle pandas numpy matplotlib seaborn scipy scikit-learn xgboost tensorflow notebook
jupyter notebook "Final-Team-4-Real-Estate-Complete 3.ipynb"
```
The notebook runs `kaggle datasets download -d ahmedshahriarsakib/usa-real-estate-dataset` and unzips `realtor-data.zip.csv` automatically. Expect long training times on ~1.1M rows.

<details>
<summary><b>📚 References</b></summary>

- Marx, S. (2024). *Majority of older homeowners plan to stay in their home as they age: Redfin.* HousingWire.
- Rothstein, R., Basile, C., & Jennings, C. (2024). *Housing Market Predictions For 2024.* [Forbes Advisor](https://www.forbes.com/advisor/mortgages/real-estate/housing-market-predictions/).
- Shakib, A. S. (2024). *USA Real Estate Dataset.* Kaggle.
- Sweet, J. (2020). *History of the housing market over the last 50 years.* [Stacker](https://stacker.com/money/history-housing-market-over-last-50-years).
- *Typical U.S. Home Values by State* (2024). [Datawrapper](https://www.datawrapper.de/_/UjLtA/).
- Yu, H., & Wu, J. (2016). *Real Estate Price Prediction with Regression and Classification.* [Stanford CS229](https://cs229.stanford.edu/proj2016/report/WuYu_HousingPrice_report.pdf).
- Banjara, B. (2023). *Guide to Build Real Estate Price Prediction Model using ML algorithms.* [Medium](https://medium.com/@rubiks1200/guide-to-build-real-estate-price-prediction-model-using-ml-algorithms-254b441057bb).
</details>

## 👥 Team
- **Outhai Xayavongsa (Thai)**
- **Laxmi Sulakshana Rapolu**
- **Daniel Shifrin**

Course: AAI-501 Introduction to Artificial Intelligence, University of San Diego (M.S. Applied Artificial Intelligence)

## 📄 License
MIT. See [License](License).

---
<div align="center">
Built by <a href="https://github.com/oxayavongsa">Outhai (Thai) Xayavongsa</a> · <a href="https://oxayavongsa.github.io/ai-automation-portfolio/">Portfolio</a>
</div>
