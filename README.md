# Machine Learning Assignment 2

**BITS ID:** 2026CT05095

**Course:** Machine Learning 

**Task:** Classification model development and comparison

## Problem Statement

Predict whether a telecom customer will churn (cancel their subscription) based on their
account, service subscription and demographic attributes. This is a 

**binary classification**
problem — the target variable is `Churn` (`Yes` / `No`) — with direct business value, since
identifying at-risk customers early lets a company target retention programs effectively.

## Dataset Description

- **Source:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data) (IBM Sample Data Sets, via Kaggle)
- **Rows / Columns:** 7,043 customers x 21 columns (20 features + target)
- **Target variable:** `Churn` (`Yes`/`No`) — encoded to `1`/`0`
- **Feature types:**
  - Numeric: `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`
  - Categorical: `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`,
    `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`,
    `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`
  - Dropped: `customerID` (identifier, not predictive)
- **Class distribution:** ~73.5% No-Churn vs ~26.5% Churn (moderately imbalanced)
- **Data quality issues found and handled:**
  - `TotalCharges` stored as string with 11 blank values for customers with 0 tenure — coerced
    to numeric and imputed with the median.
  - 22 exact duplicate rows — dropped.

## GitHub Repository Link

> [CustomerChurnPrediction](https://github.com/MonomoyDasWILP/CustomerChurnPrediction)

## Models Used

All 5 models are trained and evaluated on the **same preprocessed dataset / same train-test split**:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors Classifier
4. Naive Bayes Classifier (Gaussian)
5. Random Forest Classifier (Ensemble)

## Preprocessing Pipeline

1. Drop non-predictive identifier column (`customerID`)
2. Fix `TotalCharges` dtype and impute missing values with the median
3. Drop duplicate rows
4. Encode target (`Yes`/`No` -> `1`/`0`)
5. Train-test split: **80:20**, **stratified** on the target to preserve class distribution,
   fixed `random_state=42` for reproducibility
6. `ColumnTransformer` + `Pipeline`:
   - `StandardScaler` on numeric features
   - `OneHotEncoder` on categorical features
   - Fitted **only on the training split**, then applied (transform-only) to the test split —
     no data leakage

## Results — Model Comparison Table

| Model | Accuracy | AUC Score | Precision | Recall | F1 Score | MCC Score |
|---|---|---|---|---|---|---|
| Logistic Regression    | 0.8028 | 0.8402 | 0.6610 | 0.5242 | 0.5847 | 0.4630 |
| Decision Tree           | 0.7189 | 0.6525 | 0.4713 | 0.5081 | 0.4890 | 0.2959 |
| K-Nearest Neighbors     | 0.7530 | 0.7699 | 0.5378 | 0.4785 | 0.5064 | 0.3435 |
| Naive Bayes (Gaussian)  | 0.6861 | 0.8092 | 0.4501 | 0.8360 | 0.5851 | 0.4132 |
| Random Forest           | 0.7815 | 0.8128 | 0.6148 | 0.4677 | 0.5313 | 0.3985 |

**Graphical comparison**

*Bar Chart* 
![Model Comparison](screenshots/model_metrics_comparison.png)

*Heatmap*
![Model Comparison](screenshots/model_comparison_heatmap.png)

## Observations

| ML Model Name | Observation about model performance |
|---------------|-------------------------------------|
| **Logistic Regression** | Achieved the **highest Accuracy (80.28%)**, **highest Precision (66.10%)**, **highest MCC Score (0.463)**, and the **highest AUC Score (84.02%)** among all models. This indicates strong overall predictive performance with a good balance between identifying churn and non-churn customers. |
| **Decision Tree** | Showed the **lowest AUC Score (65.25%)** and **lowest MCC Score (0.296)** among all models. Although the Recall (50.81%) was comparable to Logistic Regression, the model's overall performance was weaker and less robust than other approaches. |
| **kNN (K-Nearest Neighbors)** | Delivered moderate performance across all evaluation metrics. Accuracy (75.30%) and AUC Score (76.94%) were reasonable, but Precision (53.78%) and Recall (47.85%) were lower than the top-performing models, indicating average classification capability. |
| **Naive Bayes** | Achieved the **highest Recall (83.60%)**, making it the best model for identifying churn cases. However, its lower Precision (45.01%) and Accuracy (68.61%) indicate a higher number of false positives. This model is suitable when minimizing missed churn cases is more important than overall accuracy. |
| **Random Forest (Ensemble)** | Achieved the **second-highest Accuracy (78.15%)**, **second-highest AUC Score (81.28%)**, and strong Precision (61.48%). It provides stable and balanced performance across metrics and is less prone to overfitting compared to a single Decision Tree. |
| **Overall Winner for this dataset** | **Logistic Regression** is the overall best-performing model because it achieved the highest Accuracy, AUC Score, Precision, and MCC Score while maintaining competitive Recall and F1 Score. If the business objective is specifically to maximize churn detection (Recall), **Naive Bayes** could also be considered; however, for balanced and reliable performance, **Logistic Regression is the recommended model.** |

## Repository / Folder Structure

```
CustomerChurnPrediction/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── test_data.csv                          # Test data created after 80-20 split of data
├── data/
│   ├── Telco-Customer-Churn.csv           # Experiment data incase direct download doesn't work
│   └── model_comparison_results.csv       # Generated evaluation metrics table
├── model/
│   └── ML_Experiment_Telco_Churn.ipynb    # Full experiment: preprocessing, 5 models, metrics
└── screenshots/
    ├── class_distribution.png             # Target class distribution
    ├── model_comparison.png               # Bar chart of all metrics across models
    └── model_comparison_heatmap.png       # Heatmap of all metrics across models
```

## Execution Instructions

💡 **Run the project using Visual Studio Code**

1. Clone the repository and open the project folder in Visual Studio Code.

2. (Recommended) Create and activate a virtual environment.

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Open the notebook:

```text
notebooks/ML_Experiment_Telco_Churn.ipynb
```

5. Select the appropriate Python kernel in Visual Studio Code and click **Run All** to execute all notebook cells.

6. Review the generated outputs:
   - Performance comparison table: `data/`
   - Bar charts and heatmaps: `screenshots/`

7. The notebook automatically saves evaluation results, visualizations, and comparison reports during execution.

### Expected Outputs

- Model performance comparison table
- Metric-wise comparison charts
- Heatmap visualization
- Observation table for model evaluation
- Exported CSV files stored in the `data/` directory
- Generated images stored in the `screenshots/` directory
