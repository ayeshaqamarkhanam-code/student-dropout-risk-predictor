# 🎓 Student Dropout Risk Predictor
 
**[Live App](https://student-dropout-risk-predictor-3bbcg7qe8xk4ubad2mvmt2.streamlit.app/)** | Built by Ayesha Qamar Khanam
 
## Problem
Colleges often identify at-risk students too late to intervene effectively. This tool predicts, using only information available at or near enrollment (demographics, financial status, and 1st-semester academic results at most), whether a student is at high risk of dropping out — so advisors can flag and support them early, before it's too late.
 
A true early-warning system can't rely on data that wouldn't exist yet at the point it needs to make a prediction — so 2nd-semester academic data is deliberately excluded from this model, even though including it would likely have improved accuracy. That tradeoff is intentional.
 
## Dataset
[UCI "Predict Students' Dropout and Academic Success"](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) — 4,424 records from a Portuguese higher education institution, 35 features, 3-class target (Dropout / Enrolled / Graduate). (Realinho et al., 2022)
 
## Approach
1. **EDA & Cleaning** (`notebooks/01_eda_and_cleaning.ipynb`) — confirmed zero missing values and duplicates; identified tuition payment status, age at enrollment, and 1st-semester performance as the strongest early signals of dropout risk.
2. **Modeling** (`notebooks/02_modeling.ipynb`) — dropped all 2nd-semester features to prevent data leakage relative to the tool's real-world use case. Tested Logistic Regression and Random Forest, each in unweighted and class-weighted configurations, to address class imbalance (50% Graduate / 32% Dropout / 18% Enrolled).
3. **Deployment** — selected model, scaler, and label encoder saved and served through an interactive Streamlit form.
## Model Comparison
 
| Model | Macro F1 | Dropout Recall | Enrolled Recall | Graduate Recall |
|---|---|---|---|---|
| Logistic Regression (unweighted) | 0.61 | 0.77 | 0.14 | 0.94 |
| Logistic Regression (`balanced`) | 0.66 | 0.65 | 0.58 | 0.77 |
| **Logistic Regression (manual weights) — deployed** | **0.66** | **0.69** | **0.60** | 0.74 |
| Random Forest (default) | 0.65 | 0.73 | 0.30 | 0.90 |
| Random Forest (`balanced`) | ~0.64 | ~0.74 | ~0.27 | ~0.83 |
 
**Why this model:** Missing an at-risk student (a false negative) is a worse outcome than a false alarm, so Dropout and Enrolled recall were prioritized over raw accuracy. Logistic Regression with manually weighted classes achieved the best Enrolled-class recall of every configuration tested, while keeping Dropout recall close to the unweighted baseline. Random Forest, in any configuration, never raised Enrolled recall above 0.30 — its splits don't separate that class as well as a weighted linear boundary does. No configuration tested achieved a "clean win" across all three classes; every adjustment traded recall on one class for another. This is treated as a genuine property of the data — the Enrolled class inherently overlaps with both other outcomes — rather than a solvable modeling error.
 
For context, the dataset's original publishing paper reported best-model performance in the 70-76% range using the full feature set (including 2nd-semester data, which this project deliberately excludes for real-world validity).
 
## Key Findings
- Students without tuition fees up to date have an **86.6%** dropout rate, vs. **24.7%** for students who are current — the strongest single signal in the dataset.
- Dropout rate roughly doubles for students older than 30 at enrollment compared to the typical-age group.
- Median 1st-semester approved units: **2** for Dropout, **5** for Enrolled, **6** for Graduate — this was also the model's single strongest predictive feature.
## Limitations
- Trained on data from one Portuguese institution; may not generalize to other institutions or countries.
- Enrolled-class recall tops out at 0.60 — roughly 4 in 10 at-risk-but-currently-enrolled students would be missed by this model.
- Coded categorical fields (parents' qualification/occupation) use numeric codes in the app rather than full text labels, as the complete 34/46-value reference tables weren't fully verifiable from public sources.
## Tech Stack
Python, pandas, scikit-learn, Streamlit, seaborn/matplotlib
 
## Run Locally
```bash
git clone https://github.com/ayeshaqamarkhanam-code/student-dropout-risk-predictor.git
cd student-dropout-risk-predictor
pip install -r app/requirements.txt
streamlit run app/app.py
```
 
## Repository Structure
```
├── data/              # dataset.csv
├── models/            # trained model, scaler, label encoder (.pkl)
├── notebooks/         # EDA and modeling notebooks
├── app/
│   ├── app.py         # Streamlit app
│   └── requirements.txt
└── README.md
```
 
