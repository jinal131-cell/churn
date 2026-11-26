Churn Prediction and Feature Importance (XGBoost)

Exercise for Data Science in Business (Explainable ML), Hochschule Furtwangen.

Task

Train a model on churn2.csv to predict which customers will not renew their contract (customer_left), check whether the model can be trusted, and look at feature importance.

Files
churn_xai.py - code (data preparation, training, evaluation, feature importance)
churn2.csv - data (1000 customers)
importance_honest_model.png - feature importance of the final model
importance_with_leakage.png - feature importance when the leaking column is included
Approach
One-hot encoding for rate; id removed (no predictive meaning).
XGBoost classifier with a 70/30 stratified train/test split.
Evaluation with precision, recall, ROC AUC and PR AUC.
Feature importance with XGBoost weight / gain / cover and permutation importance.
Important finding: target leakage

reason_to_leave is 0 for every customer who stayed and 1-3 for every customer who left. It is only known after the customer has left, so it cannot be used for prediction. With this column the model reaches 100% accuracy and uses only this feature. It was removed from the final model.

Results (without reason_to_leave)
Metric	Value
Accuracy	0.85
Precision (leavers)	0.81
Recall (leavers)	0.77 (83 of 108 found)
ROC AUC (test)	0.87
ROC AUC (train)	0.94 (slight overfitting)
PR AUC (test)	0.80 (baseline = churn rate of 36%)
Feature importance
usage_house is by far the most important feature in all methods.
complaints and rate have almost no effect (permutation importance close to 0).
Customers with low usage (below about 400) leave in about 73% of cases; above 400 only 9-14% leave.
Conclusion

The model is reasonably trustworthy and clearly better than guessing. Counter-measures should target customers with low usage.

How to run

Set PATH in churn_xai.py to the location of churn2.csv, then run:

python churn_xai.py

Requirements: pandas, xgboost, scikit-learn, matplotlib.
