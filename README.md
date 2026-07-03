
# Regression from Scratch

## Overview

This repository contains educational implementations of two fundamental machine learning algorithms — **Linear Regression** and **Logistic Regression** — built from scratch using **NumPy** and **Pandas** inside **Jupyter Notebooks**.

The project demonstrates understanding of the underlying mathematics and implementation details behind these algorithms. All model training, prediction, and optimization logic is written manually. **scikit-learn is not used to train either model** — it appears only at the end of each notebook to compare results against a trusted reference implementation.

This is a portfolio project showcasing core machine learning concepts, not a production-ready library or reusable Python package.

## Key Results

- Linear Regression implemented from scratch using NumPy and Pandas
- Logistic Regression implemented from scratch using NumPy and Pandas
- Both models validated against scikit-learn after training
- Linear Regression: **R² = 0.745** on the held-out test set
- Logistic Regression: **88.6% test accuracy** with comparable precision, recall, and F1 to scikit-learn

## Motivation

Machine learning libraries abstract away the inner workings of algorithms, making it easy to train models with minimal code. While that convenience is valuable in practice, implementing algorithms from first principles builds a stronger foundation:

- Intuition for **why** an algorithm works, not just **how** to call it
- Understanding of **cost functions**, **gradients**, and **optimization**
- Experience with **vectorized computation** and **numerical stability**
- Ability to debug models by reasoning about the math rather than treating a library as a black box

Every gradient update, normalization step, and prediction in this project is implemented explicitly.

## Features

- Linear Regression with batch gradient descent and L2 regularization
- Logistic Regression for binary classification with sigmoid activation
- Vectorized NumPy operations for predictions, gradients, and cost computation
- End-to-end data preprocessing pipelines using Pandas
- Feature scaling, one-hot encoding, and outlier handling
- Numerical stability techniques (input clipping before sigmoid, probability clipping in cross-entropy)
- Training cost visualization and model evaluation metrics
- Post-training validation against scikit-learn (both notebooks)

## Repository Structure

```
Regression_from_scratch/
├── Linear_Regression/
│   ├── LinearRegFromScratch.ipynb   # Linear regression notebook
│   ├── Train.csv                    # Training dataset (used cars)
│   └── Test.csv                     # Test dataset (used cars)
├── Logistic_Regression/
│   ├── LogisticRegFromScratch.ipynb # Logistic regression notebook
│   ├── gotem_pumpkins.csv           # Training dataset (pumpkin seeds)
│   └── freyja_pumpkins.csv          # Test dataset (pumpkin seeds)
├── images/                          # Generated result visualizations
├── LICENSE
└── README.md
```


## Technologies Used

| Tool | Role in This Project |
|---|---|
| **Python** | Primary programming language |
| **NumPy** | Vectorized numerical computation — all model math is implemented here |
| **Pandas** | Data loading, preprocessing, and feature engineering |
| **Jupyter Notebook** | Interactive development and documentation |
| **Matplotlib** | Cost convergence and prediction visualizations |
| **Seaborn** | Correlation heatmaps and confusion matrix plots |
| **scikit-learn** | **Validation only** — used after training to compute metrics and compare against a reference implementation. Never used for model fitting or optimization. |

## Datasets

### Used Car Prices (Linear Regression)

| File | Description |
|---|---|
| `Train.csv` | Training set of pre-owned vehicle listings with features such as year, kilometers driven, fuel type, engine size, and power |
| `Test.csv` | Held-out test set for final model evaluation |

The target variable is **Price** (in lakhs). Features include both numerical attributes and categorical variables (location, fuel type, transmission, company) that are one-hot encoded during preprocessing.

### Pumpkin Seed Classification (Logistic Regression)

| File | Description |
|---|---|
| `gotem_pumpkins.csv` | Training set of 2,000 pumpkin seed samples with 12 morphological features |
| `freyja_pumpkins.csv` | Test set of 500 pumpkin seed samples |

The target variable is **Class**, a binary label distinguishing two pumpkin varieties: *Çerçevelik* and *Ürgüp Sivrisi*. Features include measurements such as area, perimeter, eccentricity, and compactness.

## Implementation Details

Both implementations rely on **vectorized NumPy operations** (matrix multiplication, element-wise operations) rather than Python loops wherever practical. This improves readability and computational efficiency.

### Linear Regression

1. **Preprocessing:** Clean string-formatted numeric columns, handle missing values, apply log transforms to skewed features, compute vehicle age, and one-hot encode categorical variables.
2. **Feature Scaling:** Z-score normalize continuous features; scale the target for stable gradient descent.
3. **Model:** Initialize weights and bias; compute predictions via vectorized matrix multiplication (`X @ W + b`).
4. **Training:** Minimize MSE + L2 regularization using batch gradient descent over 1,000 epochs.
5. **Evaluation:** Denormalize predictions, compute R² and RMSE on the held-out test set.

### Logistic Regression

1. **Preprocessing:** Drop redundant features, encode binary class labels, and z-score normalize all input features.
2. **Model:** Compute linear scores via matrix multiplication; apply sigmoid activation.
3. **Numerical Stability:** Clip linear scores before the sigmoid to prevent overflow; clip predicted probabilities before computing log terms in cross-entropy loss.
4. **Training:** Minimize binary cross-entropy using batch gradient descent over 3,000 epochs.
5. **Evaluation:** Generate confusion matrices and classification reports, then compare against scikit-learn's `LogisticRegression` for validation.

## Results & Validation

### How scikit-learn Is Used

The algorithms themselves — cost functions, gradient computation, weight updates, and predictions — are implemented entirely from scratch using NumPy and Pandas. scikit-learn is imported **only after training is complete** to:

1. Compute standardized evaluation metrics
2. Fit a reference model on the same data
3. Confirm that the custom implementation produces comparable results

This comparison validates correctness; the goal is not to outperform an optimized library.

### Linear Regression — Test Set Performance

| Metric | Custom Implementation | Scikit-learn |
|--------|----------------------:|-------------:|
| R² Score | 0.7450 | 0.7822 |
| RMSE | 31.6091 | 27.0026 |

The custom implementation achieves performance reasonably close to scikit-learn. Remaining differences are expected due to optimization strategy, convergence criteria, numerical precision, and implementation details (e.g., regularization handling and feature preprocessing).

**Cost convergence** — the MSE + L2 cost decreases steadily over 1,000 epochs of batch gradient descent:

<p align="center">
  <img src="images/linear_regression_cost.png" width="600">
</p>

**Actual vs. predicted** — test-set predictions track the ideal reference line (y = x) with reasonable accuracy:

<p align="center">
  <img src="images/linear_regression_predictions.png" width="600">
</p>

### Logistic Regression — Test Set Performance

| Metric | Custom Implementation | Scikit-learn |
|--------|----------------------:|-------------:|
| Accuracy | 0.8860 | 0.8820 |
| Precision | 0.8661 | 0.8619 |
| Recall | 0.8922 | 0.8879 |
| F1 Score | 0.8790 | 0.8747 |

The custom implementation performs on par with scikit-learn across all classification metrics. Training set accuracy (88.45%) is consistent with test performance, indicating the model generalizes without severe overfitting.

**Loss convergence** — binary cross-entropy loss decreases over 3,000 epochs of batch gradient descent:

<p align="center">
  <img src="images/logistic_regression_loss.png" width="600">
</p>

**Confusion matrix (test set)** — the model correctly classifies the majority of both pumpkin seed varieties:

<p align="center">
  <img src="images/logistic_regression_confusion_matrix.png" width="600">
</p>

## Lessons Learned

During development of the Linear Regression implementation, I initially tuned hyperparameters (such as regularization strength and outlier thresholds) using the **test dataset**, which introduced **data leakage** into the evaluation pipeline. After recognizing the issue, I corrected the workflow by separating model development from final evaluation and reserving the test set exclusively for final performance assessment.

This reinforced a critical principle in machine learning: **the test set must remain untouched during model development**. The project strengthened my understanding of proper evaluation practices and the consequences of data leakage on reported model performance.

## Future Improvements

- Feature engineering (polynomial features, interaction terms)
- Ridge/Lasso regularization with cross-validated hyperparameter tuning
- Mini-batch and stochastic gradient descent variants
- Additional evaluation metrics (MAE, adjusted R², ROC-AUC)
- Multiclass Logistic Regression (softmax / one-vs-rest)
- Improved visualization (learning rate schedules, decision boundaries)
- K-fold cross-validation for more robust performance estimates

## License

This project is licensed under the [MIT License](LICENSE).
