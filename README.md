# Big Mart Sales Intelligence

Retail sales regression and business analytics using Python, SQL, scikit-learn and XGBoost. This project extends an earlier XGBoost implementation with model comparison, statistical analysis and error diagnostics.

## Live Interactive Dashboard

[Launch the Big Mart Sales Intelligence Dashboard](https://big-mart-sales-intelligence.streamlit.app/)

Explore retail sales patterns, model performance, segment-level prediction errors, permutation feature importance and business insights through an interactive Streamlit dashboard.


## Results
- 8,523 labelled observations; 1,705 held out for evaluation.
- XGBoost: MAE 717.57, RMSE 1,021.22, R² 0.6163.
- RMSE reduction of 38.18% against the mean baseline.
- 5,681 unlabelled predictions generated; 39 negative estimates clipped to zero in the notebook. Evaluation metrics are unconstrained.

## Method
SQLite analytics, exploratory Kruskal–Wallis test, deterministic feature engineering, fold-specific preprocessing, five-fold model comparison, randomised tuning, held-out evaluation, segment errors, grouped product stress test and permutation importance.

## Dashboard
Install dependencies and run from the repository root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard reads saved aggregate reports; it does not perform live inference. The notebook requires separately obtained Train.csv and Test.csv in Colab. It also requires numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, xgboost and joblib. The recorded scikit-learn version is 1.6.1.

## Dataset Source and Acknowledgements

- **Dataset:** BigMart Sales Data
- **Kaggle uploader:** brijbhushannanda1979
- **Source:** https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data
- **Licence displayed on Kaggle:** CC0 — Public Domain
- **Dataset files:** Train.csv and Test.csv
- **Training dataset:** 8,523 records
- **Unlabelled test dataset:** 5,681 records

This educational portfolio project extends the original sales prediction exercise through statistical analysis, SQL analytics, feature engineering, regression modelling, hyperparameter optimisation, explainable AI and interactive business intelligence.

The raw datasets and individual sales predictions are not redistributed in this repository.

The original reporting period and currency are unspecified. Results represent experimental predictive performance rather than actual commercial outcomes.
## Limitations

- The dataset covers only 10 retail outlets, limiting the generalisability of the findings to other retail environments.
- The original sales reporting period and currency are unspecified.
- Missing values in product weight and outlet size require imputation, which may introduce uncertainty.
- The dataset does not provide sufficient historical sales information for time-series forecasting or seasonal demand analysis.
- Model performance has not been externally validated on independent retail datasets or previously unseen outlets.
- Feature importance identifies predictive relationships rather than causal effects.
- Business recommendations are illustrative and have not been validated through real-world commercial experiments.
- The dashboard is an analytical prototype rather than a production-ready sales forecasting system.
