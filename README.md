<div align="center">
 
<img src="readme_assets/robust-regression-banner.gif" alt="Robust Regression Engine animated banner" width="100%">
 
# Robust Regression Engine
 
**Building Reliable Predictions Through Intelligent Machine Learning.**
 
Created by **Tej Patel** · [github.com/tejpatel1034-lang](https://github.com/tejpatel1034-lang)
 
![Python](https://img.shields.io/badge/Python-3.12-367BFF?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Regression-A855F7)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-00E5FF?logo=scikitlearn&logoColor=black)
![NumPy](https://img.shields.io/badge/NumPy-2.5.4-0D1424?logo=numpy)
![pandas](https://img.shields.io/badge/pandas-3.0.6-151B2B?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-charts-367BFF)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-A855F7?logo=jupyter&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-local_app-00E5FF?logo=streamlit&logoColor=black)
![GitHub](https://img.shields.io/badge/GitHub-portfolio-0D1424?logo=github)
![Status](https://img.shields.io/badge/status-models_trained-22C55E)
 
</div>

## Presentation Video Link 
**https://drive.google.com/file/d/1gr3MukYWjyaR2dhHf158UtChMsQooGPX/view?usp=sharing**
 
## Table of Contents
 
- [Executive Summary](#executive-summary)
- [Project Introduction](#project-introduction)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Machine Learning Architecture](#machine-learning-architecture)
- [Project Workflow](#project-workflow)
- [Dataset Description](#dataset-description)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preprocessing](#data-preprocessing)
- [Mathematical Foundations](#mathematical-foundations)
- [Regularization](#regularization)
- [Cross-Validation Techniques](#cross-validation-techniques)
- [Regression Algorithms](#regression-algorithms)
  - [Linear Regression](#linear-regression)
  - [Ridge Regression](#ridge-regression)
  - [Lasso Regression](#lasso-regression)
  - [Decision Tree Regressor](#decision-tree-regressor)
  - [Random Forest Regressor](#random-forest-regressor)
  - [Linear SVR](#linear-svr)
  - [Polynomial SVR](#polynomial-svr)
  - [RBF SVR](#rbf-svr)
- [Hyperparameter Optimization](#hyperparameter-optimization)
- [Model Evaluation](#model-evaluation)
- [Model Performance Comparison](#model-performance-comparison)
- [Overfitting and Underfitting](#overfitting-and-underfitting)
- [Residual Analysis](#residual-analysis)
- [Feature Importance](#feature-importance)
- [Best Model Selection](#best-model-selection)
- [Business Interpretation](#business-interpretation)
- [Streamlit Application](#streamlit-application)
- [Project Directory Structure](#project-directory-structure)
- [Technology Stack](#technology-stack)
- [Installation Guide](#installation-guide)
- [Execution Guide](#execution-guide)
- [Visualization Gallery](#visualization-gallery)
- [Project Results](#project-results)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Learning Outcomes](#learning-outcomes)
- [AI Motion Graphics & Cinematic Visualization](#ai-motion-graphics--cinematic-visualization)
- [Interview Questions](#interview-questions)
- [Development Roadmap](#development-roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Author Profile](#author-profile)
- [Acknowledgements](#acknowledgements)
- [Final Summary](#final-summary)
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Executive Summary
 
This project predicts house prices in Indian rupees from property size, structure, location indicators, age and sale date. It compares eight regression models under one procedure: an 80/20 train-test split, 5-fold cross-validation on the training data, and a grid search for each model's settings.
 
**Headline result:** Support Vector Regression with an RBF kernel had the lowest cross-validation RMSE (about ₹22.1 lakh). On 760 unseen properties it scored **R² 0.939**, RMSE ₹22.1 lakh and MAE ₹16.1 lakh.
 
Algorithms used: Linear, Ridge, Lasso, Decision Tree, Random Forest, and SVR with linear, polynomial and RBF kernels. Possible applications include first-pass price estimation and valuation support. The main learning outcome is that a model should be chosen by validation evidence, not by how complex it is.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Project Introduction
 
Regression estimates a number, here a price, from input features. A useful model must do more than fit the rows it has seen: it must **generalize** to new ones. In this project "robust" means stable across different data splits, controlled against overfitting and checked on held-out data. It does not mean that a robust loss such as Huber regression is used.
 
Reliability matters because a price estimate can influence a negotiation or an investment. A model that looks excellent in training and fails on new properties is worse than a modest one that behaves predictably.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Problem Statement
 
A basic house price model can overfit and give unstable predictions. The terms behind that:
 
| Term | Meaning | Sign to look for |
|---|---|---|
| Overfitting | Learns noise along with the pattern | Training score far above test score |
| Underfitting | Too simple for the pattern | Both scores lower than achievable |
| High variance | Model changes a lot when data changes | Scores differ widely between folds |
| High bias | Systematic error from strong assumptions | Errors persist however much data is added |
| Poor generalization | Weak on unseen data | Large generalization gap |
| Outlier sensitivity | Extreme rows pull the fit | Squared-error models shift noticeably |
| Instability | Small data changes, large output changes | Unsteady coefficients or tree splits |
 
**Regularization** limits model complexity, and **cross-validation** measures stability on several splits. Together they address most of these risks. Neither removes outlier sensitivity by itself.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Project Objectives
 
**Technical objectives**
- Implement linear, tree-based and kernel regression models.
- Optimize hyperparameters with `GridSearchCV`.
- Compare four cross-validation strategies.
- Evaluate with MSE, MAE, RMSE and R², and compare the results.
 
**Business objectives**
- Produce reliable price estimates.
- Support, not replace, human pricing decisions.
- Reduce prediction error against a linear baseline.
- Show which property attributes drive the estimates.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Machine Learning Architecture
 
```mermaid
flowchart TD
    A[Dataset] --> B[Data Validation] --> C[Exploratory Data Analysis]
    C --> D[Data Preprocessing] --> E[Feature Engineering] --> F[Train-Test Split]
    F --> G[Feature Scaling inside Pipeline] --> H[Model Training] --> I[Cross-Validation]
    I --> J[Hyperparameter Optimization] --> K[Model Evaluation] --> L[Model Comparison]
    L --> M[Best Model Selection] --> N[Prediction]
```
 
In code, scaling, training, cross-validation and tuning happen together: the grid search refits the scaler inside every fold.
 
![System architecture](readme_assets/architecture.png)
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Project Workflow
 
![Machine learning workflow](readme_assets/machine-learning-workflow.png)
 
| Stage | Purpose |
|---|---|
| Data checks | Confirm shape, types, missing values and duplicates |
| EDA | Understand distributions and relationships |
| Date features | Turn `sale_date` into year and month |
| Split | Keep 20% unseen for the final check |
| Scaling | Put features on comparable scales for linear models and SVR |
| Grid search | Choose settings by 5-fold CV |
| Evaluation | Measure train and test performance |
| Comparison | Rank by CV RMSE and save the winner |
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Dataset Description
 
**Source:** the real estate dataset supplied with the course project brief ([shared Drive folder](https://drive.google.com/drive/folders/1nxWU6cqJSZp2PG_XRFjswh-mjkvim19A?usp=sharing)). How the data was originally collected is not documented.
 
**Shape:** 3,800 rows × 12 columns. **Target:** `house_price_inr`. Sale dates run from January 2010 to December 2023.
 
| Column | Type | Range | Description |
|---|---|---|---|
| `property_id` | integer | 200001–203800 | Identifier, not used for modelling |
| `sale_date` | date text | 2010–2023 | Date of sale |
| `area_sqft` | integer | 500–3776 | Floor area |
| `bedrooms` | integer | 1–7 | Bedroom count |
| `bathrooms` | integer | 1–6 | Bathroom count |
| `location_score` | float | 1–10 | Location rating |
| `property_age` | integer | 1–80 | Age in years |
| `distance_city_km` | float | 1–38.7 | Distance to the city |
| `near_school` | binary | 0/1 | School nearby |
| `near_metro` | binary | 0/1 | Metro nearby |
| `crime_rate_index` | float | 0.5–12 | Crime indicator |
| `house_price_inr` | integer | ₹15.1 lakh – ₹5.93 crore | **Target** |
 
| Statistic | Price | Area (sq ft) | Age (years) | Location score |
|---|---|---|---|---|
| Mean | ₹2.07 crore | 1,717 | 22.5 | 6.50 |
| Median | ₹1.99 crore | 1,700.5 | 20 | 6.5 |
| Std. dev. | ₹87.1 lakh | 583 | 12.3 | 1.77 |
 
**Quality:** 0 missing values and 0 duplicate rows. All predictors are numeric; `near_school` and `near_metro` are binary flags. There are no text categories.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Exploratory Data Analysis
 
The dataset is complete, so no imputation or de-duplication was needed.
 
**Target distribution.** Price is moderately right-skewed (skewness 0.58): a few expensive homes stretch the upper tail.
 
![Target distribution](readme_assets/target-distribution.png)
 
**Skewness of features.** `property_age` is the most skewed (1.05). Area (0.17), bedrooms and bathrooms (0.26), distance (0.19) and crime index (0.20) are close to symmetric.
 
**Correlations.** With price: area 0.85, bedrooms 0.73, bathrooms 0.61, location score 0.43, distance −0.28. Area and bedrooms correlate at 0.84, bedrooms and bathrooms at 0.83, and location score and distance at −0.68. This multicollinearity can make individual linear coefficients harder to interpret.
 
![Correlation heatmap](readme_assets/correlation-heatmap.png)
 
**Outliers (1.5 × IQR rule).** Property age 104 rows, price 52, area 22, location score 20, crime index 13, distance 13. They were **kept**, because unusual homes can be genuine.
 
**Relationships.** Price rises clearly with area, and the spread widens for larger homes. A correlation near zero, as for the school and metro flags, shows no linear link but does not prove no effect.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Data Preprocessing
 
| Step | What was done | Why |
|---|---|---|
| Cleaning | Checked only; nothing to fix | No missing or duplicate data |
| Date extraction | `sale_year`, `sale_month` | Models cannot use raw dates directly |
| Feature selection | Dropped `property_id`, `sale_date`, target | An ID carries no price information |
| Encoding | None | No categorical text columns |
| Split | 80/20, `random_state=42` (3,040 / 760) | Honest final check |
| Standardization | `StandardScaler` inside a `Pipeline` | Prevents validation data leaking into scaling |
| Target scaling | Used for SVR only | Rupee values are too large for meaningful C and ε |
 
```python
import pandas as pd
from sklearn.model_selection import train_test_split
 
df = pd.read_csv("data/house_price_dataset.csv", parse_dates=["sale_date"])
df["sale_year"] = df.sale_date.dt.year
df["sale_month"] = df.sale_date.dt.month
 
X = df.drop(columns=["property_id", "sale_date", "house_price_inr"])
y = df["house_price_inr"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
 
```python
from sklearn.preprocessing import StandardScaler
 
scaler = StandardScaler().fit(X_train)   # fit on training data only
X_train_scaled = scaler.transform(X_train)
```
 
Standardization computes $z = (x - \mu)/\sigma$ using the training mean and standard deviation.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Mathematical Foundations
 
**Linear regression** predicts a weighted sum:
 
$$\hat{y} = \beta_0 + \sum_{j=1}^{p}\beta_j x_j$$
 
**Ordinary Least Squares** picks the weights that minimize squared error. Large misses count disproportionately.
 
$$\min_{\beta}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2$$
 
**Ridge** adds a squared penalty, preferring smaller weights:
 
$$\min_{\beta}\sum_{i}(y_i-\hat{y}_i)^2+\alpha\sum_{j}\beta_j^2$$
 
**Lasso** (in scikit-learn's scaling) adds an absolute-value penalty, which can set weights to exactly zero:
 
$$\min_{\beta}\frac{1}{2n}\sum_{i}(y_i-\hat{y}_i)^2+\alpha\sum_{j}|\beta_j|$$
 
**Decision tree:** choose the split that most reduces squared error in the two child nodes, then predict each leaf's mean.
 
$$\min_{j,s}\left[\sum_{x_i\in L}(y_i-\bar{y}_L)^2+\sum_{x_i\in R}(y_i-\bar{y}_R)^2\right]$$
 
**Random forest:** average $B$ trees, each built on a bootstrap sample. Averaging reduces variance.
 
$$\hat{y}=\frac{1}{B}\sum_{b=1}^{B}T_b(x)$$
 
**SVR:** find a flat function that ignores errors smaller than $\varepsilon$ and penalizes larger ones with weight $C$.
 
$$\min\ \frac12\lVert w\rVert^2+C\sum_i\max(0,\ |y_i-f(x_i)|-\varepsilon)$$
 
The RBF kernel measures similarity between two properties, so nearby ones influence each other more:
 
$$K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$$
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Regularization
 
Regularization adds a cost for complexity. It trades a little extra **bias** for lower **variance**. `alpha` sets the strength: near zero behaves like OLS, very large values shrink almost everything and underfit.
 
| Aspect | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | Sum of squared weights | Sum of absolute weights |
| Exact zeros | Generally no | Yes, at sufficient alpha |
| Feature selection | No | Yes |
| Correlated features | Tends to share weight | Tends to favour one |
| Chosen alpha here | 2.395 | 12,690 |
| CV RMSE here | ₹24.95 lakh | ₹24.95 lakh |
 
```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
 
ridge = make_pipeline(StandardScaler(), Ridge(alpha=2.395)).fit(X_train, y_train)
lasso = make_pipeline(StandardScaler(), Lasso(alpha=12690, max_iter=50000)).fit(X_train, y_train)
```
 
![Ridge vs Lasso coefficients](readme_assets/ridge-vs-lasso.png)
 
**Observation:** at the selected alpha, Lasso set no coefficient to zero, and both behave almost like plain linear regression. With 3,040 rows and 11 features, there was little overfitting to remove. The alpha values are not comparable between the two, because their objectives are scaled differently.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Cross-Validation Techniques
 
The general estimate averages the error over $K$ validation folds: $CV=\frac1K\sum_{k=1}^{K}E_k$.
 
| Method | How it works | Advantage | Limitation | Suits |
|---|---|---|---|---|
| K-Fold | K parts, each validates once | Efficient use of data | Folds may differ by chance | General independent data |
| Stratified K-Fold | Folds keep bin proportions; price cut into 10 quantiles | Balanced target ranges | Regression needs binning | Skewed targets |
| Leave-One-Out | K = n, one row validates at a time | Trains on nearly everything | Costly; per-row R² undefined | Small datasets |
| Time Series Split | Train on the past, validate on the next block | Respects time order | Early folds train on little data | Forecasting |
 
```python
from sklearn.model_selection import KFold, cross_val_score
 
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = -cross_val_score(ridge, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")
```
 
These strategies were compared on **Ridge and Lasso**, in the notebook:
 
| Strategy | Ridge RMSE (₹ lakh) | Lasso RMSE (₹ lakh) | Ridge fold std |
|---|---|---|---|
| K-Fold | 24.95 | 24.95 | 0.89 |
| Stratified K-Fold | 24.94 | 24.93 | 0.71 |
| Time Series Split | 24.94 | 24.91 | 1.11 |
| LOOCV | 24.93 | 24.93 | not applicable |
 
![Cross-validation comparison](readme_assets/cross-validation.png)
 
Averages agree closely. LOOCV's RMSE is computed from all held-out predictions pooled together.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Regression Algorithms
 
All eight are implemented.
 
### Linear Regression
Fits one weight per feature by OLS. **Parameters:** none tuned. **Advantages:** fast and readable. **Limitations:** misses curves and interactions, affected by outliers. **Role:** baseline, test R² 0.920.
 
### Ridge Regression
Linear model with an L2 penalty. **Parameter:** `alpha`. **Advantage:** stable with correlated features. **Limitation:** still linear. **Role:** regularized model, test R² 0.920.
 
### Lasso Regression
Linear model with an L1 penalty. **Parameters:** `alpha`, `max_iter`. **Advantage:** can select features. **Limitation:** may pick arbitrarily among correlated ones. **Role:** regularized model, test R² 0.920.
 
### Decision Tree Regressor
Splits data by thresholds and predicts leaf averages. **Parameters:** `max_depth`, `min_samples_split`, `min_samples_leaf`. **Advantages:** non-linear, no scaling. **Limitations:** high variance, step-shaped output. **Role:** shows overfitting control: unrestricted test R² 0.866, tuned 0.907.
 
### Random Forest Regressor
Averages 100 trees. **Parameters:** `max_depth`, `min_samples_leaf`, `max_features`. **Advantages:** steadier than one tree. **Limitations:** less readable, cannot extrapolate beyond training targets. **Role:** ensemble comparison, test R² 0.929.
 
```python
from sklearn.ensemble import RandomForestRegressor
 
forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42)
forest.fit(X_train, y_train)
```
 
### Linear SVR
SVR with a linear kernel. **Parameters:** `C`, `epsilon`. **Advantage:** tolerant of small errors. **Limitation:** linear shape. **Role:** kernel comparison, test R² 0.919.
 
### Polynomial SVR
Uses polynomial interactions (default degree 3). **Parameters:** `C`, `gamma`, `epsilon`. **Advantage:** models interactions. **Limitation:** sensitive to settings. **Role:** weakest here, test R² 0.889 within the grid tried.
 
### RBF SVR
Similarity-based non-linear fit. **Parameters:** `C`, `gamma`, `epsilon`. **Advantage:** flexible smooth curves. **Limitations:** needs scaling, slows on large data, hard to explain. **Role:** selected model, test R² 0.939.
 
```python
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
 
svr = TransformedTargetRegressor(
    regressor=make_pipeline(StandardScaler(), SVR(C=100, gamma=0.003, epsilon=0.05)),
    transformer=StandardScaler(),
).fit(X_train, y_train)
```
 
![Regression curves on area](readme_assets/regression-visualization.png)
 
This chart is an illustration using area only, with separate settings. It is not the multi-feature models behind the results.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Hyperparameter Optimization
 
Hyperparameters are chosen before fitting. `GridSearchCV` tries every combination, scores each with 5-fold CV on negative RMSE (higher is better in scikit-learn), then refits the best on all training data as `best_estimator_`.
 
| Model | Grid | Selected |
|---|---|---|
| Ridge | 30 alphas, 10⁻³ to 10⁴ | alpha 2.395 |
| Lasso | 30 alphas, 10¹ to 10⁷ | alpha 12,690 |
| Decision Tree | depth 4, 6, 8, 10, 12, none; split 2, 10, 30; leaf 1, 5, 10, 20 | depth 8, split 2, leaf 20 |
| Random Forest | depth 12, none; leaf 1, 3; features 0.5, 1.0 | depth none, leaf 3, features 1.0 |
| SVR Linear | C 0.1, 1, 10; ε 0.05, 0.1, 0.2 | C 10, ε 0.2 |
| SVR Poly | C 0.1, 1, 10; γ 0.03, 0.1; ε 0.1 | C 10, γ 0.1, ε 0.1 |
| SVR RBF | C 1, 10, 100; γ 0.003, 0.01, 0.03; ε 0.05, 0.1 | C 100, γ 0.003, ε 0.05 |
 
Several winners sit on a grid edge, including all three RBF values, so a wider search may improve on these.
 
```python
from sklearn.model_selection import GridSearchCV
 
search = GridSearchCV(ridge, {"ridge__alpha": [0.1, 1, 10]}, cv=kf,
                      scoring="neg_root_mean_squared_error")
search.fit(X_train, y_train)
print(search.best_params_)
```
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Model Evaluation
 
| Metric | Formula | Interpretation |
|---|---|---|
| MSE | $\frac1n\sum(y_i-\hat y_i)^2$ | Squared units; punishes large misses |
| MAE | $\frac1n\sum\lvert y_i-\hat y_i\rvert$ | Average miss in rupees |
| RMSE | $\sqrt{MSE}$ | Rupees, weighted toward large misses |
| R² | $1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$ | Share of variation explained |
 
**Example:** if two homes are missed by ₹10 lakh and ₹30 lakh, MAE is ₹20 lakh but RMSE is about ₹22.4 lakh, because the larger miss weighs more. An R² of 0.939 does **not** mean 93.9% of predictions are correct.
 
```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
 
pred = svr.predict(X_test)
mse = mean_squared_error(y_test, pred)
print(mse, mse ** 0.5, mean_absolute_error(y_test, pred), r2_score(y_test, pred))
```
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Model Performance Comparison
 
RMSE and MAE are in ₹ lakh; MSE is in ₹². "CV RMSE" is the validation score used for ranking. Training RMSE is derived from training R² and the training target variance.
 
| Model | Train RMSE | CV RMSE | Test RMSE | Test MAE | Test MSE | Train R² | Test R² |
|---|---|---|---|---|---|---|---|
| **SVR RBF** | 21.32 | 22.12 | 22.13 | 16.14 | 4.899e+12 | 0.939 | 0.939 |
| Random Forest | 12.86 | 23.89 | 23.92 | 17.47 | 5.723e+12 | 0.978 | 0.929 |
| Lasso | 24.83 | 24.95 | 25.42 | 19.46 | 6.464e+12 | 0.917 | 0.920 |
| Ridge | 24.82 | 24.95 | 25.40 | 19.45 | 6.453e+12 | 0.917 | 0.920 |
| Linear | 24.82 | 24.95 | 25.40 | 19.46 | 6.450e+12 | 0.917 | 0.920 |
| SVR Linear | 24.87 | 24.96 | 25.51 | 19.44 | 6.508e+12 | 0.917 | 0.919 |
| Decision Tree | 22.91 | 27.35 | 27.35 | 20.22 | 7.480e+12 | 0.930 | 0.907 |
| SVR Poly | 25.29 | 28.49 | 29.87 | 21.57 | 8.919e+12 | 0.914 | 0.889 |
 
![Model comparison](readme_assets/model-comparison.png)
 
Test MAE and MSE are reported; training MAE and MSE were not recorded. Source: [`model_comparison.csv`](outputs/evaluation_results/model_comparison.csv).
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Overfitting and Underfitting
 
| Model | Train R² vs test R² | Reading |
|---|---|---|
| Linear, Ridge, Lasso, SVR Linear | about 0.917 vs 0.920 | Stable, some underfit compared with RBF |
| Decision Tree, unrestricted | 1.000 vs 0.866 | Clear overfitting |
| Decision Tree, tuned | 0.930 vs 0.907 | Mild gap |
| Random Forest | 0.978 vs 0.929 | Noticeable gap, still strong |
| SVR Poly | 0.914 vs 0.889 | Weak and slightly unstable |
| SVR RBF | 0.939 vs 0.939 | No visible gap |
 
The generalization gap is the difference between training and unseen performance. More complexity usually lowers bias and raises variance. Regularization and limits such as leaf size pull variance down. A test score slightly above training, as in the linear models, can occur by chance in a particular split.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Residual Analysis
 
A residual is actual minus predicted: $e_i=y_i-\hat y_i$. For SVR RBF on the test set:
 
- Mean ₹0.41 lakh and median −₹0.15 lakh, so there is little overall bias.
- Standard deviation ₹22.1 lakh.
- Half of the predictions are within ₹11.6 lakh, and 90% within ₹36.8 lakh.
- Median absolute percentage error 6.5%; mean 8.0%.
 
![Residual analysis](readme_assets/residual-analysis.png)
 
Random scatter around zero is the goal. A funnel shape indicates **heteroscedasticity**, meaning error size changes with price; inspect the left panel for it, especially at higher prices. No formal test of heteroscedasticity or normality has been run. SVR does not require normal residuals, but their spread still matters when judging uncertainty.
 
![Actual vs predicted](readme_assets/actual-vs-predicted.png)
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Feature Importance
 
**Model-specific** importance comes from a model's internals, such as tree split gains or linear weights. **Model-agnostic** permutation importance shuffles one feature and measures how much the score drops, so it works for RBF SVR.
 
![Permutation importance](readme_assets/feature-importance.png)
 
| Feature | Drop in test R² |
|---|---|
| `area_sqft` | 1.263 |
| `location_score` | 0.424 |
| `property_age` | 0.014 |
| all others | 0.002 or less |
 
A drop above 1 means shuffling area makes predictions worse than guessing the mean. The Random Forest agrees: area 0.75 and location score 0.21. Correlated features can share or hide importance, and importance is not causation.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Best Model Selection
 
**SVR with RBF kernel** was selected because:
 
1. **Error:** lowest CV RMSE, ₹22.1 lakh against ₹23.9 lakh for Random Forest.
2. **Generalization:** training and test R² both 0.939.
3. **Consistency:** the test set confirms the CV ranking of the top two.
4. **Complexity and interpretability:** the trade-off is that it is harder to explain than a linear model; it keeps 2,449 of 3,040 training rows as support vectors.
5. **Usefulness:** test MAE is about ₹3.3 lakh lower than the linear models.
 
Fold-by-fold spread was not saved for SVR, so its stability across folds is not separately reported. If explainability matters more than accuracy, Ridge is a reasonable alternative.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Business Interpretation
 
- **Price estimation and valuation support:** a starting figure for an agent or analyst.
- **Market analysis:** shows that size and location dominate in this data.
- **Investment research:** flag listings far from the estimate for closer review.
- **Pricing decisions:** compare a proposed price with the model's estimate.
 
A prediction is **not** a guaranteed market value. The app shows a single number without an interval. Treat errors of the sizes listed under residual analysis as normal, and larger ones as possible.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Streamlit Application
 
The app is implemented in [`app/streamlit_app.py`](app/streamlit_app.py). It has been tested headlessly, but **no public deployment URL exists yet**.
 
- **Interface:** number inputs, sliders, two checkboxes and a button.
- **Inputs:** all 11 model features, including sale year (2010–2023) and month.
- **Model loading:** reads `models/best_regression_model.pkl` with Joblib.
- **Prediction and output:** builds a one-row DataFrame and shows the price in rupees.
- **Error handling:** widgets restrict ranges. Custom handling for a missing or incompatible model file is **not implemented**. Unusual input combinations are not rejected.
 
```python
import joblib
 
joblib.dump(svr, "example_model.pkl", compress=3)   # example filename
model = joblib.load("models/best_regression_model.pkl")
print(model.predict(X_test.head(1)))
```
 
Only load pickle files you trust.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Project Directory Structure
 
```
├── data/house_price_dataset.csv      raw data
├── notebooks/Robust_Regression_Engine.ipynb   analysis and theory answers
├── src/
│   ├── __init__.py                   package marker
│   ├── data_preprocessing.py         loading, date features, split
│   ├── model_training.py             grids, tuning, saving
│   └── model_evaluation.py           metrics table and plots
├── models/best_regression_model.pkl  saved SVR
├── outputs/
│   ├── plots/                        plots from training
│   └── evaluation_results/           CSV results
├── reports/theory_documentation.pdf  theory answers
├── app/streamlit_app.py              web app
├── readme_assets/                    README visuals
├── screenshots/                      empty, for your captures
├── README.md
├── requirements.txt
└── .gitignore
```
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Technology Stack
 
| Tool | Version | Use |
|---|---|---|
| Python | 3.12 | Language |
| NumPy | 2.5.4 | Numerics |
| pandas | 3.0.6 | Data handling |
| scikit-learn | 1.9.1 | Models and evaluation |
| Joblib | 1.6.0 | Model saving |
| Matplotlib | unpinned | Charts |
| Streamlit | unpinned | App |
| Jupyter | installed separately | Notebook |
| Git and GitHub | any recent | Version control and hosting |
 
Seaborn is not used.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Installation Guide
 
Windows PowerShell, with Python 3.12 and Git installed. Change the repository name if yours differs.
 
```powershell
git clone https://github.com/tejpatel1034-lang/Robust_Regression_Engine.git
cd Robust_Regression_Engine
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt jupyter
pip check
python -c "import sklearn; print(sklearn.__version__)"
```
 
If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and retry.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Execution Guide
 
Run these from the project root.
 
```powershell
# Notebook: open it, then choose Restart and Run All
jupyter notebook notebooks/Robust_Regression_Engine.ipynb
 
# Check preprocessing
python -c "from src.data_preprocessing import load_split; print(load_split()[0].shape)"
 
# Train, evaluate and save the best model (a few minutes)
python -m src.model_training
 
# Launch the app
streamlit run app/streamlit_app.py
```
 
Evaluation runs as part of training. Training overwrites the model, result CSV and plots in `outputs/`. The README images are separate and do not update automatically.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Visualization Gallery
 
| Correlation heatmap | Target distribution |
|---|---|
| ![Heatmap](readme_assets/correlation-heatmap.png) | ![Target](readme_assets/target-distribution.png) |
| **Regression comparison** | **Ridge vs Lasso** |
| ![Curves](readme_assets/regression-visualization.png) | ![Coefficients](readme_assets/ridge-vs-lasso.png) |
| **Cross-validation** | **Model comparison** |
| ![CV](readme_assets/cross-validation.png) | ![Models](readme_assets/model-comparison.png) |
| **Actual vs predicted** | **Residuals** |
| ![Actual](readme_assets/actual-vs-predicted.png) | ![Residuals](readme_assets/residual-analysis.png) |
| **Feature importance** | |
| ![Importance](readme_assets/feature-importance.png) | |
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Project Results
 
- **Best model:** SVR RBF, test R² 0.939, RMSE ₹22.1 lakh, MAE ₹16.1 lakh.
- **Cross-validation:** four strategies gave nearly the same RMSE for Ridge and Lasso.
- **Regularization:** negligible gain over OLS on this data.
- **Linear vs non-linear:** RBF SVR and Random Forest beat the linear models, but not every non-linear model did; the tuned tree and polynomial SVR were worse.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Limitations
 
- The random split mixes past and future sales, so results do not measure forecasting ability.
- The data's origin and collection method are undocumented; performance elsewhere is unknown.
- Outliers were kept and no robust-loss model was compared.
- Grids were small and several best values lie on their edges.
- CV strategy comparison covers only Ridge and Lasso.
- The same CV guided tuning and model ranking; nested CV was not used.
- No prediction intervals, monitoring or unit tests.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Future Improvements
 
All of the following are **planned ideas, not existing features**: XGBoost, LightGBM, CatBoost, Bayesian optimization, SHAP explanations, interaction and ratio features, a log-price target, prediction intervals, a REST API, Docker, cloud deployment, CI/CD, model monitoring and automated retraining.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Learning Outcomes
 
The project demonstrates leakage-safe pipelines, regularization, four validation strategies, grid search, comparison across model families, diagnosis of overfitting, permutation importance, model persistence and a small web interface.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## AI Motion Graphics & Cinematic Visualization
 
The banner above was drawn with Python from the project data; it is not AI video. This prompt is for an optional cinematic version, which is **pending**:
 
> A futuristic midnight machine learning laboratory in deep black (#080B14) and navy (#0D1424). Floating numerical data points assemble into a scatter plot; glowing cyan regression curves fit themselves to it. Animated mathematical equations, decision tree branches and support vector margins appear in turn beside holographic data dashboards. Elegant purple and blue lighting, slow cinematic camera movement, seamless transitions, sophisticated technical atmosphere, premium AI startup branding, 4K, 16:5 wide frame, no fabricated metrics or readable numbers.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Interview Questions
 
**1. What is regression?** Predicting a continuous value, here a house price, from features.
 
**2. What is regularization?** A penalty on complexity that reduces variance at the cost of some bias.
 
**3. Ridge vs Lasso?** L2 shrinks weights; L1 can also zero them.
 
**4. Why scale before Ridge or Lasso?** The penalty depends on coefficient size, which depends on feature units.
 
**5. Why did regularization barely help here?** There are many rows per feature, so plain OLS was not overfitting much.
 
**6. What does a larger alpha do?** Stronger shrinkage; too large causes underfitting.
 
**7. Why cross-validate?** One split can be lucky; several give a steadier estimate.
 
**8. Why keep a test set as well?** CV scores guide choices, so an untouched set gives a cleaner check.
 
**9. Why bin prices for Stratified K-Fold?** Stratification needs classes, and price is continuous.
 
**10. Why is LOOCV expensive?** It fits the model once per training row, 3,040 times here.
 
**11. When is Time Series Split needed?** When the model will predict the future from the past.
 
**12. What is data leakage?** Information from validation data influencing training, such as fitting a scaler on all rows.
 
**13. How did you detect overfitting?** The unrestricted tree scored 1.000 in training and 0.866 in test.
 
**14. How does Random Forest reduce variance?** It averages trees trained on bootstrap samples; with `max_features` below 1.0 the trees also differ more.
 
**15. Do trees need scaling?** No. Threshold splits depend on order, not units.
 
**16. What is epsilon in SVR?** A tolerance band inside which errors cost nothing.
 
**17. What does C control?** The penalty for errors outside the band; higher fits more closely.
 
**18. What does gamma control?** How local each point's influence is; higher means more local.
 
**19. Why scale the target for SVR?** So C and epsilon work on a sensible numeric scale.
 
**20. What is GridSearchCV?** An exhaustive search of listed settings, scored by cross-validation.
 
**21. Why is the RMSE scorer negative?** scikit-learn maximizes scores, so errors are negated.
 
**22. RMSE vs MAE?** RMSE weighs large errors more heavily.
 
**23. Can R² be negative?** Yes, when a model is worse than predicting the mean.
 
**24. Why choose SVR over Random Forest?** Lower CV RMSE and a much smaller train-test gap.
 
**25. What would you improve first?** A time-based holdout and a wider RBF grid.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Development Roadmap
 
- [x] Data audit and EDA
- [x] Preprocessing pipeline
- [x] Eight regression models
- [x] Grid search and four CV strategies
- [x] Evaluation tables and plots
- [x] Saved model and local Streamlit app
- [x] Theory PDF and README
- [ ] Public app deployment
- [ ] Screenshots
- [ ] Video explanation
- [ ] Time-based validation of the final model
- [ ] Unit tests
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Contributing
 
1. Fork the repository and create a branch such as `feature/time-holdout`.
2. Make a focused change and run `python -m src.model_training`.
3. Report metrics before and after.
4. Open a pull request describing what changed and why.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## License
 
No license file is included, so no open-source reuse rights are granted by default. The author can add one, such as MIT, if reuse is intended. The dataset's terms are not documented.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Author Profile
 
<div align="center">
 
### Tej Patel
Machine Learning · Data Science
 
[**GitHub: @tejpatel1034-lang**](https://github.com/tejpatel1034-lang)
 
</div>
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Acknowledgements
 
Thanks to the open-source communities behind Python, NumPy, pandas, scikit-learn, Matplotlib, Joblib, Jupyter, Streamlit and Pillow.
 
<img src="readme_assets/separator.svg" alt="" width="100%">
 
## Final Summary
 
Robust Regression Engine takes a house price problem from raw CSV to a working app, with every reported number traceable to the code. The selected RBF SVR explains about 94% of price variation on held-out data. Just as important are the honest boundaries: it is an estimate from one dataset, not yet tested against future sales.
 
