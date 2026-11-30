# Big Mart Sales Intelligence

Retail sales regression and business analytics using Python, SQL, scikit-learn and XGBoost. This project extends an earlier XGBoost implementation with model comparison, statistical analysis and error diagnostics.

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

## Limitations and data provenance
Original dataset source and publication permissions are not verified. Keep this repository and its derived reports private until permissions are confirmed. Raw datasets, individual predictions and trained model are excluded. Currency and observation period are unknown. This is not chronological forecasting, and results do not establish causation or new-outlet performance. AI tools assisted redevelopment; the author is responsible for reviewing and understanding the implementation.
