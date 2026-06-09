# 🚦 Flipkart Gridlock Hackathon 2.0: Traffic Demand Prediction

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-brightgreen.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2+-yellow.svg)
![Score](https://img.shields.io/badge/Leaderboard_Score-91.20%20%2F%20100-success.svg)

This repository contains the complete machine learning pipeline and solution for the **Flipkart Gridlock Hackathon 2.0** hosted on HackerEarth. The goal of the competition was to predict normalized traffic demand (0–1) for urban road segments identified by geohashes.

**🏆 Best Leaderboard Score:** 91.20 / 100 
**📊 Evaluation Metric:** `max(0, 100 × R²)`

---

## 📑 Table of Contents
- [Overview & Insights](#-overview--insights)
- [Repository Structure](#-repository-structure)
- [Solution Architecture](#-solution-architecture)
- [Competition Context](#-competition-context)
- [How to Run](#-how-to-run)

---

## 🧠 Overview & Insights
Predicting traffic demand in this dataset presented unique challenges, primarily due to severe temporal distribution shifts between the training and test sets. 

**Key Data Insights:**
- The test set only covers 47 out of the 96 possible time slots in a day. Models trained blindly on all 96 slots heavily overfit.
- `timestamp` is in `H:MM` format rather than a continuous datetime, preventing standard time-series lag features.
- Demand is highly right-skewed, with most values near zero.

---

## 📂 Repository Structure

```text
├── gridlock_v10_documented.ipynb  # Main executable notebook with the full pipeline
├── approach.docx                  # Detailed documentation of methodology and failed experiments
├── train.csv                      # Training dataset (48 & 49 days)
├── test.csv                       # Test dataset (49th day only)
├── submission.csv                 # Final predicted outputs for the test set
└── README.md                      # Project overview
```

---

## 🛠️ Solution Architecture
The final solution (v10) uses a robust 5-stage machine learning pipeline designed to counter severe temporal distribution shifts between the training and test sets:

1. **Feature Engineering**
   - Time-of-day parsing from `H:MM` strings and day-of-week tracking (`day % 7`).
   - Missing value imputation using global medians for environmental factors (Temperature, RoadType, Weather).
   - Creation of complex spatial-temporal interaction variables.

2. **Location Clustering (KMeans)**
   - Performed KMeans clustering on historical geohash demand profiles to segment city zones into 5 distinct behavioral groups.

3. **Target Encoding**
   - Cluster-aware mean target encoding applied across geohashes, hours, and road types to provide models with structural spatial context.

4. **5-Fold OOF Stacking**
   - Generated Out-Of-Fold (OOF) predictions using a diverse set of base estimators to prevent data leakage:
     - **LightGBM** (Primary gradient booster, version ≥ 4.0)
     - **XGBoost** (Secondary gradient booster, version ≥ 2.0)
     - **CatBoost** (Tertiary gradient booster, version ≥ 1.2)
     - **Ridge Regression** (Linear baseline)

5. **Ridge Meta-Blend**
   - A final Ridge Regression meta-model blends the OOF predictions from the base learners to output steady, generalized traffic demand forecasts.

---

## 📊 Competition Context
Based on the official HackerEarth discussion forums, the practical performance ceiling for legitimate Machine Learning approaches on this dataset is approximately **91.5–92.0**. 

* **The Data Leak:** Top-100 leaderboard scores achieving a perfect 100/100 appear to exploit a known data leak. The platform reused data from an older competition that contained records up to day 61. Participants who recognized this could join test rows directly to the older dataset to retrieve ground-truth demand values.
* **Legitimate Standing:** Honest competitors using advanced feature engineering and gradient boosting are clustered in the **90.8–91.7** range. This repository's score of **91.20** represents a highly competitive, **100% legitimate** ML approach.

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone [https://github.com/yourusername/flipkart-gridlock-hackathon.git](https://github.com/yourusername/flipkart-gridlock-hackathon.git)
   cd flipkart-gridlock-hackathon
   ```
2. **Install dependencies**
   ```bash
   pip install pandas numpy "scikit-learn>=1.3" "lightgbm>=4.0" "xgboost>=2.0" "catboost>=1.2" "pygeohash>=1.2" jupyter
   ```
3. **Execute the pipeline**
   Launch Jupyter Notebook and open the main executable file:
   ```bash
   jupyter notebook gridlock_v10_documented.ipynb
   ```
   Run all cells sequentially. The notebook will automatically process train.csv and test.csv, execute the full 5-stage machine learning pipeline, and generate the final      submission.csv in the root directory.
