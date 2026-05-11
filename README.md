# Machine Learning Classification Project – Community Detection Data

This repository contains a machine learning classification project completed as part of the Introduction To Machine Learning course.  
The names of co-authors have been anonymized upon request. The repository is published for portfolio and CV purposes.
The goal of the project was to predict whether a modified community detection algorithm improves network modularity.

The project compares several classification models, including Logistic Regression, k-Nearest Neighbors, AdaBoost, Random Forest and XGBoost. The evaluation was based on cross-validation accuracy.

## Project overview

The task was based on simulation data related to community detection algorithms in social networks.  
The target variable, `y_modularity`, indicates whether the modified algorithm achieved a better modularity score than the baseline algorithm.

The project included:

- exploratory data analysis,
- preprocessing of numerical, binary and categorical variables,
- prevention of data leakage,
- model training and comparison,
- hyperparameter tuning,
- cross-validation-based evaluation,
- final model selection for prediction.

## My contribution

My main contribution to the group project included:

- implementing and tuning the k-Nearest Neighbors classifier,
- training selected machine learning models,
- comparing model performance using cross-validation results,
- contributing to the final model selection and interpretation of results.

## Methods

The following models were trained and compared:

| Model | Best setup | Mean Accuracy | Std Accuracy |
|---|---:|---:|---:|
| Random Forest | 300 trees, `max_depth=None`, `min_samples_leaf=1` | 0.927950 | 0.015527 |
| XGBoost | 300 trees, `max_depth=10`, `learning_rate=0.1` | 0.927809 | 0.010870 |
| kNN | StandardScaler + One-Hot Encoding, `k=9` | 0.867298 | 0.017054 |
| AdaBoost | 200 estimators, `learning_rate=1.0` | 0.810748 | 0.015360 |
| Logistic Regression | StandardScaler + One-Hot Encoding, `max_iter=1000` | 0.724022 | 0.027472 |

## Validation strategy

The models were evaluated using 10-fold GroupKFold cross-validation.

GroupKFold was used because the dataset contained repeated simulations for the same experimental setups.  
This helped prevent related observations from the same simulation setup from appearing in both training and validation folds, reducing the risk of overly optimistic evaluation results.

## Data leakage prevention

Several variables directly related to post-simulation quality metrics were removed before model training:

- `modularity`
- `nmi`
- `ri`
- `ari`

These variables could have leaked information about the target variable and artificially increased model performance.

Preprocessing was performed inside scikit-learn pipelines to avoid leakage during cross-validation. Numerical variables were imputed and standardized, while categorical variables were imputed and one-hot encoded.

## Key results

The best-performing model was Random Forest, achieving a mean accuracy of approximately 0.928.  
XGBoost achieved a very similar result, while kNN also performed strongly with a mean accuracy of approximately 0.867.

The results suggest that non-linear models, especially tree-based ensemble methods, were better suited to this classification task than linear models.

## Repository structure

```text
ML-Classification-Project/
├── README.md
├── raport.ipynb
├── raportWum.pdf
├── requirements.txt
├── .gitignore
└── content/
    ├── test_X.csv
    ├── training_X.csv
    └── training_Y.csv