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
