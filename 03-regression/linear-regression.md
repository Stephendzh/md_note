# Linear Regression

> **Author:** Statistical Learning Notes
> **Topic:** Supervised Learning - Regression
> **Last Updated:** March 2026

---

## Table of Contents

1. [Introduction](#introduction)
2. [Mathematical Foundation](#mathematical-foundation)
3. [Simple Linear Regression](#simple-linear-regression)
4. [Multiple Linear Regression](#multiple-linear-regression)
5. [Model Evaluation](#model-evaluation)
6. [Assumptions](#assumptions)
7. [Implementation](#implementation)
8. [Regularization](#regularization)
9. [Complexity Analysis](#complexity-analysis)

---

## Introduction

**Linear Regression** is a fundamental supervised learning algorithm used for predicting a continuous target variable based on one or more predictor variables. It models the relationship between dependent variable $Y$ and independent variable(s) $X$ as a linear function.

### Key Concepts

- **Dependent Variable (Response):** $Y$ - The variable we want to predict
- **Independent Variable (Feature):** $X$ - The input variable(s) used for prediction
- **Coefficients:** $\beta$ - Parameters that define the linear relationship
- **Residuals:** $\epsilon$ - The difference between observed and predicted values

### Use Cases

| Application | Target Variable | Features |
|-------------|----------------|----------|
| House Price Prediction | Price ($Y) | Square footage, location, bedrooms ($X$) |
| Sales Forecasting | Revenue ($Y$) | Ad spend, seasonality, competitors ($X$) |
| Risk Assessment | Loss amount ($Y$) | Credit score, income, history ($X$) |

---

## Mathematical Foundation

### The Linear Model

The general form of a linear regression model is:

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_p X_p + \epsilon$$

Where:
- $Y$ = Dependent variable
- $X_1, X_2, \ldots, X_p$ = Independent variables
- $\beta_0$ = Intercept (bias term)
- $\beta_1, \beta_2, \ldots, \beta_p$ = Slope coefficients
- $\epsilon$ = Error term (residuals)

### Matrix Notation

$$\mathbf{Y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$$

Where:
$$
\mathbf{Y} = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}, \quad
\mathbf{X} = \begin{bmatrix} 1 & x_{11} & x_{12} & \cdots & x_{1p} \\ 1 & x_{21} & x_{22} & \cdots & x_{2p} \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 1 & x_{n1} & x_{n2} & \cdots & x_{np} \end{bmatrix}, \quad
\boldsymbol{\beta} = \begin{bmatrix} \beta_0 \\ \beta_1 \\ \vdots \\ \beta_p \end{bmatrix}
$$

---

## Simple Linear Regression

### Model Equation

$$Y = \beta_0 + \beta_1 X + \epsilon$$

### Parameter Estimation (OLS)

The Ordinary Least Squares (OLS) method minimizes the Residual Sum of Squares (RSS):

$$RSS = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{n} (y_i - \beta_0 - \beta_1 x_i)^2$$

#### Closed-form Solution

$$\hat{\beta}_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2} = \frac{Cov(X,Y)}{Var(X)}$$

$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$

Where:
- $\bar{x}$ = Mean of X
- $\bar{y}$ = Mean of Y
- $Cov(X,Y)$ = Covariance between X and Y
- $Var(X)$ = Variance of X

### Geometric Interpretation

The regression line is the "line of best fit" that minimizes the vertical distances (residuals) between observed data points and the line itself.

```
    Y
    │
    │      ●  (y_i, x_i)
    │     ╱│  residual = y_i - ŷ_i
    │    ╱ │
    │   ╱  │
    │  ╱   │
    │ ╱    │
    │╜─────────────> X
     ŷ_i = β₀ + β₁x_i
```

---

## Multiple Linear Regression

### Model Equation

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_p X_p + \epsilon$$

### OLS Solution (Matrix Form)

$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{Y}$$

**Requirements:**
- $\mathbf{X}^T \mathbf{X}$ must be invertible
- No perfect multicollinearity among features
- $n > p$ (more observations than features)

### Interpretation of Coefficients

For feature $X_j$:
- $\beta_j$ represents the **change in Y** for a **one-unit increase in X_j**, holding all other variables constant
- This is the **ceteris paribus** interpretation

---

## Model Evaluation

### Key Metrics

#### 1. Residual Sum of Squares (RSS)

$$RSS = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

#### 2. Total Sum of Squares (TSS)

$$TSS = \sum_{i=1}^{n}(y_i - \bar{y})^2$$

#### 3. R-Squared (Coefficient of Determination)

$$R^2 = 1 - \frac{RSS}{TSS} = \frac{TSS - RSS}{TSS}$$

- **Range:** $[0, 1]$
- **Interpretation:** Proportion of variance in Y explained by X
- **Limitation:** Always increases with more features

#### 4. Adjusted R-Squared

$$R^2_{adj} = 1 - \frac{RSS/(n-p-1)}{TSS/(n-1)} = 1 - (1-R^2)\frac{n-1}{n-p-1}$$

- Penalizes model complexity
- Better for comparing models with different numbers of features

#### 5. Mean Squared Error (MSE)

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

#### 6. Root Mean Squared Error (RMSE)

$$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

- In same units as target variable
- More interpretable than MSE

#### 7. Mean Absolute Error (MAE)

$$MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

- Less sensitive to outliers than MSE/RMSE

---

## Assumptions

### Gauss-Markov Assumptions

1. **Linearity:** The relationship between X and Y is linear
2. **Independence:** Observations are independent of each other
3. **Homoscedasticity:** Constant variance of errors ($Var(\epsilon|X) = \sigma^2$)
4. **No Perfect Multicollinearity:** No feature is a perfect linear combination of others
5. **Exogeneity:** $E[\epsilon|X] = 0$ (errors have mean zero)

### Additional Assumptions for Inference

6. **Normality:** Errors are normally distributed ($\epsilon \sim N(0, \sigma^2)$)

### Diagnostic Checks

| Assumption | Check Method | Visual Tool |
|------------|--------------|-------------|
| Linearity | Residuals vs Fitted plot | Scatter plot |
| Independence | Durbin-Watson test | — |
| Homoscedasticity | Breusch-Pagan test | Residuals vs Fitted |
| Multicollinearity | VIF (Variance Inflation Factor) | Correlation matrix |
| Normality | Shapiro-Wilk, Q-Q plot | Q-Q plot |

### Violation Consequences

| Violation | Consequence | Solution |
|-----------|-------------|----------|
| Non-linearity | Biased estimates | Transform features, use polynomial terms |
| Heteroscedasticity | Inefficient estimates, wrong SE | Weighted Least Squares, robust SE |
| Multicollinearity | Unstable estimates | Remove features, regularization (Ridge/Lasso) |
| Non-normality | Invalid inference (p-values, CI) | Transform Y, bootstrap |

---

## Implementation

### Python (scikit-learn)

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load data
data = pd.read_csv('data.csv')
X = data[['feature1', 'feature2', 'feature3']]
y = data['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and fit model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Intercept: {model.intercept_:.4f}")
print(f"Coefficients: {model.coef_}")
print(f"R²: {r2:.4f}")
print(f"RMSE: {np.sqrt(mse):.4f}")
```

---

## Regularization

### Why Regularize?

- Prevent overfitting
- Handle multicollinearity
- Feature selection (Lasso)

### Ridge Regression (L2 Penalty)

$$\hat{\boldsymbol{\beta}}_{ridge} = \arg\min_{\boldsymbol{\beta}} \sum_{i=1}^{n}(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij})^2 + \lambda \sum_{j=1}^{p}\beta_j^2$$

**Closed-form solution:**
$$\hat{\boldsymbol{\beta}}_{ridge} = (\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{Y}$$

**Properties:**
- Shrinks coefficients toward zero
- Keeps all features
- $\lambda = 0$: OLS
- $\lambda \to \infty$: coefficients $\to 0$

### Lasso Regression (L1 Penalty)

$$\hat{\boldsymbol{\beta}}_{lasso} = \arg\min_{\boldsymbol{\beta}} \sum_{i=1}^{n}(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij})^2 + \lambda \sum_{j=1}^{p}|\beta_j|$$

**Properties:**
- Shrinks coefficients toward zero
- **Can set coefficients exactly to zero** (feature selection)
- No closed-form solution (requires optimization)
- Useful for high-dimensional data

### Elastic Net

Combines L1 and L2 penalties:

$$\text{Loss} = RSS + \lambda_1 \sum_{j=1}^{p}|\beta_j| + \lambda_2 \sum_{j=1}^{p}\beta_j^2$$

**Advantages:**
- Handles correlated features better than Lasso
- Performs feature selection like Lasso
- More stable than Lasso alone

### Comparison

| Method | Penalty | Feature Selection | Multicollinearity |
|--------|---------|-------------------|-------------------|
| OLS | None | No | Poor |
| Ridge | L2 | No | Good |
| Lasso | L1 | Yes | Poor (arbitrary) |
| Elastic Net | L1 + L2 | Yes | Good |

---

## Complexity Analysis

### Training Complexity

| Method | Time Complexity | Space Complexity |
|--------|-----------------|------------------|
| OLS (Closed-form) | $O(np^2 + p^3)$ | $O(p^2)$ |
| OLS (Gradient Descent) | $O(k \cdot n \cdot p)$ | $O(p)$ |
| Ridge (Closed-form) | $O(np^2 + p^3)$ | $O(p^2)$ |
| Lasso (Coordinate Descent) | $O(k \cdot n \cdot p)$ | $O(p)$ |
| Elastic Net | $O(k \cdot n \cdot p)$ | $O(p)$ |

Where:
- $n$ = number of observations
- $p$ = number of features
- $k$ = number of iterations

### Prediction Complexity

| Method | Time Complexity |
|--------|-----------------|
| All Methods | $O(p)$ |

### Key Insights

- **Closed-form OLS** becomes slow when $p$ is large (>10,000)
- **Gradient descent** is preferred for large $n$ and $p$
- **Prediction** is always fast regardless of method
- **Lasso** requires iterative optimization (no closed form)
- **Ridge** has closed form but matrix inversion is $O(p^3)$

---

## References

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
2. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer.
3. Montgomery, D. C., Peck, E. A., & Vining, G. G. (2012). *Introduction to Linear Regression Analysis*. Wiley.

---

**Next Topics:** [Logistic Regression](./logistic-regression.md) | [Polynomial Regression](./polynomial-regression.md) | [Generalized Linear Models](./glm.md)
