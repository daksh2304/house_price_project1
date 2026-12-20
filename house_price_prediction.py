# %% [markdown]
# # House Price Prediction - 100,000 records
# Uses every method from class: EDA, data cleaning, one-hot encoding, multicollinearity,
# train/test split, baseline (lazy guess), Simple + Multiple Linear Regression,
# Normal Equation, Gradient Descent (from scratch), Polynomial Regression (degree selection),
# Ridge + Lasso, KNN, overfitting vs underfitting, cross-validation, MAE / MSE / RMSE / R2.
#
# Run in VS Code / Jupyter (each "# %%" is a cell) or: python house_price_prediction.py

# %%
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if os.environ.get("HEADLESS"):          # set HEADLESS=1 to only save plots (no windows)
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

SEED = 42
try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # running inside a notebook
    BASE = Path.cwd()
PLOTS = BASE / "plots"
PLOTS.mkdir(exist_ok=True)
CSV_PATH = BASE / "house_price_100k.csv"


def finish(name):
    """Save the current figure to plots/ and show it."""
    plt.tight_layout()
    plt.savefig(PLOTS / f"{name}.png", dpi=130)
    plt.show()
    plt.close()


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


# %% [markdown]
# ## 1. Generate the 100,000-record dataset
# Prices are in lakhs. The data is made realistic on purpose:
# curved relationships (so Polynomial Regression helps), a duplicated feature (area in sq.m ->
# multicollinearity), a useless random column (Lasso should drop it), missing values and
# duplicate rows (data cleaning).

# %%
def generate_dataset(n=100_000, seed=SEED):
    rng = np.random.default_rng(seed)

    cities = ["Mumbai", "Pune", "Ahmedabad", "Surat", "Vadodara", "Rajkot"]
    city_base = {"Mumbai": 60, "Pune": 35, "Ahmedabad": 25,
                 "Surat": 20, "Vadodara": 18, "Rajkot": 12}
    furnishing_bonus = {"Unfurnished": 0, "Semi-Furnished": 3, "Furnished": 7}

    city = rng.choice(cities, n, p=[0.12, 0.16, 0.24, 0.17, 0.17, 0.14])
    area = np.clip(rng.normal(1400, 450, n), 400, 4000).round()
    bedrooms = np.clip(np.round(area / 600 + rng.normal(0, 0.6, n)), 1, 6).astype(int)
    bathrooms = np.clip(bedrooms - rng.integers(0, 2, n), 1, 5)
    floors = rng.integers(1, 4, n)
    age = rng.integers(0, 41, n)
    distance = np.clip(rng.gamma(3, 3, n), 0.5, 40).round(1)
    parking = rng.integers(0, 2, n)
    furnishing = rng.choice(list(furnishing_bonus), n, p=[0.4, 0.4, 0.2])

    price = (
        np.array([city_base[c] for c in city])
        + 0.035 * area + 0.0000045 * area ** 2          # curved effect of area
        + 2.5 * bedrooms + 2.0 * bathrooms + 1.5 * floors
        - 0.8 * age + 0.007 * age ** 2                  # curved effect of age
        - 1.0 * distance + 0.012 * distance ** 2        # curved effect of distance
        + 4.0 * parking
        + np.array([furnishing_bonus[f] for f in furnishing])
        + rng.normal(0, 6, n)                           # random noise
    ).clip(min=5).round(2)

    df = pd.DataFrame({
        "house_id": np.arange(1, n + 1),
        "city": city,
        "area_sqft": area,
        "area_sqm": (area * 0.0929).round(1),           # same info as area_sqft
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floors": floors,
        "age_years": age.astype(float),
        "distance_km": distance,
        "parking": parking,
        "furnishing": furnishing,
        "random_noise": rng.normal(0, 1, n).round(3),   # useless on purpose
        "price_lakh": price,
    })

    # ~1% missing values
    df.loc[rng.choice(n, n // 100, replace=False), "age_years"] = np.nan
    df.loc[rng.choice(n, n // 100, replace=False), "distance_km"] = np.nan
    # 200 duplicate rows (total stays exactly n rows)
    dup_to = rng.choice(n, 200, replace=False)
    dup_from = rng.choice(n, 200, replace=False)
    df.iloc[dup_to] = df.iloc[dup_from].values
    return df


if not CSV_PATH.exists():
    generate_dataset().to_csv(CSV_PATH, index=False)
    print("Dataset created:", CSV_PATH.name)

df = pd.read_csv(CSV_PATH)

# %% [markdown]
# ## 2. Understand the data (EDA)

# %%
pd.set_option("display.max_columns", 50, "display.width", 200)
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nInfo:")
df.info()
print("\nStatistics:\n", df.describe().round(2))
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())

# %%
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
sns.histplot(df["price_lakh"], bins=60, kde=True, ax=ax[0, 0])
ax[0, 0].set_title("Price distribution (lakh)")
sample = df.sample(4000, random_state=SEED)
sns.scatterplot(data=sample, x="area_sqft", y="price_lakh", hue="city", s=12, ax=ax[0, 1])
ax[0, 1].set_title("Price vs area")
df.groupby("city")["price_lakh"].mean().sort_values().plot.barh(ax=ax[1, 0], color="steelblue")
ax[1, 0].set_title("Average price by city (lakh)")
sns.scatterplot(data=sample, x="age_years", y="price_lakh", s=12, ax=ax[1, 1])
ax[1, 1].set_title("Price vs age (curved relationship)")
finish("01_eda_overview")

# %%
numeric_cols = df.select_dtypes("number").drop(columns="house_id")
plt.figure(figsize=(9, 7))
sns.heatmap(numeric_cols.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap")
finish("02_correlation_heatmap")

corr_area = df["area_sqft"].corr(df["area_sqm"])
print(f"Multicollinearity check: corr(area_sqft, area_sqm) = {corr_area:.2f} -> drop area_sqm")

# %% [markdown]
# ## 3. Clean and prepare the data

# %%
df = df.drop_duplicates().copy()
df["age_years"] = df["age_years"].fillna(df["age_years"].median())
df["distance_km"] = df["distance_km"].fillna(df["distance_km"].median())
df = df.drop(columns=["house_id", "area_sqm"])      # id has no meaning, area_sqm is a duplicate
print("After cleaning:", df.shape, "| missing:", int(df.isnull().sum().sum()),
      "| duplicates:", int(df.duplicated().sum()))


def encode(frame):
    """One-hot encode categorical columns (get_dummies)."""
    return pd.get_dummies(frame, columns=["city", "furnishing"], drop_first=True, dtype=int)


data = encode(df)
X = data.drop(columns="price_lakh")
y = data["price_lakh"]
print("Features:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
print(f"Train: {X_train.shape}   Test: {X_test.shape}")

# %% [markdown]
# ## 4. Helpers: evaluation + models written from scratch

# %%
results, fitted = [], {}


def evaluate(name, model, Xtr, ytr, Xte, yte):
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_seconds = time.perf_counter() - t0
    p_tr, p_te = model.predict(Xtr), model.predict(Xte)
    row = {
        "model": name,
        "train_rmse": rmse(ytr, p_tr),
        "test_rmse": rmse(yte, p_te),
        "test_mae": mean_absolute_error(yte, p_te),
        "test_mse": mean_squared_error(yte, p_te),
        "test_r2": r2_score(yte, p_te),
        "fit_seconds": fit_seconds,
    }
    results.append(row)
    fitted[name] = model
    print(f"{name:<38} train RMSE {row['train_rmse']:7.3f} | test RMSE {row['test_rmse']:7.3f} "
          f"| MAE {row['test_mae']:6.3f} | R2 {row['test_r2']:.4f} | {fit_seconds:5.1f}s")
    return row


class NormalEquationRegression(RegressorMixin, BaseEstimator):
    """theta = (X^T X)^-1 X^T y   (matrix transpose, multiplication and inverse)."""

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), np.asarray(X)]
        self.theta_ = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ np.asarray(y)
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), np.asarray(X)] @ self.theta_


class GradientDescentRegression(RegressorMixin, BaseEstimator):
    """Linear regression trained with batch Gradient Descent on the MSE cost."""

    def __init__(self, learning_rate=0.1, epochs=300):
        self.learning_rate = learning_rate
        self.epochs = epochs

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.y_mean_, self.y_std_ = y.mean(), y.std()
        yz = (y - self.y_mean_) / self.y_std_
        n = len(X)
        self.w_, self.b_ = np.zeros(X.shape[1]), 0.0
        self.cost_history_ = []
        for _ in range(self.epochs):
            error = X @ self.w_ + self.b_ - yz
            self.cost_history_.append(np.mean(error ** 2))          # cost function (MSE)
            self.w_ -= self.learning_rate * (2 / n) * (X.T @ error)            # dJ/dw
            self.b_ -= self.learning_rate * 2 * error.mean()                   # dJ/db
        return self

    def predict(self, X):
        return (np.asarray(X) @ self.w_ + self.b_) * self.y_std_ + self.y_mean_


# %% [markdown]
# ## 5. Baseline + Linear Regression family

# %%
print("=== Baseline and linear models ===")
evaluate("Baseline (lazy guess = mean)", DummyRegressor(strategy="mean"),
         X_train, y_train, X_test, y_test)

evaluate("Simple Linear (area only)", LinearRegression(),
         X_train[["area_sqft"]], y_train, X_test[["area_sqft"]], y_test)

multiple_lr = make_pipeline(StandardScaler(), LinearRegression())
evaluate("Multiple Linear Regression", multiple_lr, X_train, y_train, X_test, y_test)

evaluate("Normal Equation (NumPy)", make_pipeline(StandardScaler(), NormalEquationRegression()),
         X_train, y_train, X_test, y_test)

gd_model = make_pipeline(StandardScaler(), GradientDescentRegression(learning_rate=0.1, epochs=300))
evaluate("Gradient Descent (from scratch)", gd_model, X_train, y_train, X_test, y_test)

gap = np.abs(gd_model.predict(X_test) - multiple_lr.predict(X_test)).max()
print(f"\nGradient Descent vs sklearn - biggest prediction difference: {gap:.4f} lakh")

history = gd_model[-1].cost_history_
plt.figure(figsize=(7, 4))
plt.plot(history)
plt.xlabel("Epoch")
plt.ylabel("Cost (MSE, scaled target)")
plt.title("Gradient Descent - cost decreases every epoch")
finish("03_gradient_descent_cost")

# Which features matter most? (coefficients on standardized features)
coefs = pd.Series(multiple_lr[-1].coef_, index=X.columns).sort_values()
plt.figure(figsize=(8, 6))
coefs.plot.barh(color=np.where(coefs > 0, "seagreen", "indianred"))
plt.title("Multiple Linear Regression - feature impact (standardized)")
finish("04_feature_impact")

# %% [markdown]
# ## 6. Polynomial Regression - choose the degree using a validation set
# (the test set is not touched while choosing)

# %%
CORE = ["area_sqft", "age_years", "distance_km"]       # features with curved effects


def poly_pipeline(degree, final_model):
    poly = ColumnTransformer(
        [("poly", Pipeline([("scale", StandardScaler()),
                            ("poly", PolynomialFeatures(degree, include_bias=False))]), CORE)],
        remainder="passthrough")
    return Pipeline([("features", poly), ("scale", StandardScaler()), ("model", final_model)])


X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED)

degrees = range(1, 7)
deg_rows = []
for d in degrees:
    m = poly_pipeline(d, LinearRegression()).fit(X_tr, y_tr)
    deg_rows.append({"degree": d, "train_rmse": rmse(y_tr, m.predict(X_tr)),
                     "val_rmse": rmse(y_val, m.predict(X_val))})
deg_df = pd.DataFrame(deg_rows)
print("=== Polynomial degree selection (validation) ===")
print(deg_df.round(3).to_string(index=False))

# simplest degree that is within 0.2% of the best validation RMSE
best_val = deg_df["val_rmse"].min()
best_degree = int(deg_df[deg_df["val_rmse"] <= best_val * 1.002]["degree"].min())
print(f"\nChosen degree: {best_degree}")

plt.figure(figsize=(7, 4.5))
plt.plot(deg_df["degree"], deg_df["train_rmse"], "o-", label="Train RMSE")
plt.plot(deg_df["degree"], deg_df["val_rmse"], "s-", label="Validation RMSE")
plt.axvline(best_degree, color="grey", linestyle="--", label=f"chosen degree = {best_degree}")
plt.xlabel("Polynomial degree")
plt.ylabel("RMSE (lakh)")
plt.title("Underfitting (degree 1) -> good fit")
plt.legend()
finish("05_polynomial_degree")

print("\n=== Polynomial models on the test set ===")
evaluate("Polynomial Regression (degree 1)", poly_pipeline(1, LinearRegression()),
         X_train, y_train, X_test, y_test)
evaluate(f"Polynomial Regression (degree {best_degree})",
         poly_pipeline(best_degree, LinearRegression()), X_train, y_train, X_test, y_test)

# %% [markdown]
# ## 7. Regularization - Ridge (L2) and Lasso (L1)

# %%
def sweep_alpha(model_class, alphas):
    rows = []
    for a in alphas:
        m = poly_pipeline(best_degree, model_class(alpha=a)).fit(X_tr, y_tr)
        rows.append({"alpha": a, "train_rmse": rmse(y_tr, m.predict(X_tr)),
                     "val_rmse": rmse(y_val, m.predict(X_val))})
    return pd.DataFrame(rows)


ridge_alphas = [0.01, 0.1, 1, 10, 100, 1000, 10000]
lasso_alphas = [0.001, 0.01, 0.1, 0.5, 1, 5]
ridge_sweep = sweep_alpha(Ridge, ridge_alphas)
lasso_sweep = sweep_alpha(Lasso, lasso_alphas)
best_ridge = float(ridge_sweep.loc[ridge_sweep["val_rmse"].idxmin(), "alpha"])
best_lasso = float(lasso_sweep.loc[lasso_sweep["val_rmse"].idxmin(), "alpha"])
print("=== Ridge alpha sweep ===\n", ridge_sweep.round(3).to_string(index=False))
print("\n=== Lasso alpha sweep ===\n", lasso_sweep.round(3).to_string(index=False))
print(f"\nBest alpha -> Ridge: {best_ridge} | Lasso: {best_lasso}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, sweep, title in [(ax[0], ridge_sweep, "Ridge (L2)"), (ax[1], lasso_sweep, "Lasso (L1)")]:
    a.plot(sweep["alpha"], sweep["train_rmse"], "o-", label="Train")
    a.plot(sweep["alpha"], sweep["val_rmse"], "s-", label="Validation")
    a.set_xscale("log")
    a.set_xlabel("alpha (penalty strength)")
    a.set_ylabel("RMSE (lakh)")
    a.set_title(title)
    a.legend()
finish("06_ridge_lasso_alpha")

print("\n=== Regularized models on the test set ===")
evaluate(f"Ridge (degree {best_degree}, alpha={best_ridge:g})",
         poly_pipeline(best_degree, Ridge(alpha=best_ridge)), X_train, y_train, X_test, y_test)
lasso_name = f"Lasso (degree {best_degree}, alpha={best_lasso:g})"
evaluate(lasso_name, poly_pipeline(best_degree, Lasso(alpha=best_lasso)),
         X_train, y_train, X_test, y_test)

# Lasso feature selection: how many coefficients became exactly zero?
lasso_pipe = fitted[lasso_name]
names = lasso_pipe[:-1].get_feature_names_out()
lasso_coef = pd.Series(lasso_pipe[-1].coef_, index=names)
print(f"\nLasso set {int((lasso_coef == 0).sum())} of {len(lasso_coef)} coefficients to exactly 0")
noise_name = [n for n in names if n.endswith("random_noise")][0]
print(f"Coefficient of the useless 'random_noise' column -> {lasso_coef[noise_name]:.4f}")

# A stronger penalty shows Lasso's feature selection: weak features are switched off completely
strong_lasso = poly_pipeline(best_degree, Lasso(alpha=0.1)).fit(X_train, y_train)
strong_coef = pd.Series(strong_lasso[-1].coef_, index=names)
removed = [n.split("__")[-1] for n in strong_coef[strong_coef == 0].index]
print(f"\nLasso with alpha=0.1 removes {len(removed)} of {len(strong_coef)} features: {removed}")
print(f"Test RMSE with alpha=0.1: {rmse(y_test, strong_lasso.predict(X_test)):.3f} "
      "(almost the same, but with a simpler model)")

# %% [markdown]
# ## 8. KNN Regression (nearest neighbours)

# %%
print("=== KNN ===")
evaluate("KNN Regressor (k=10)", make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10)),
         X_train, y_train, X_test, y_test)

# %% [markdown]
# ## 9. Overfitting vs Underfitting demo - small training sample
# With 100,000 rows a big model is safe. With only 150 rows a high degree memorises the noise.

# %%
small_idx = np.random.default_rng(SEED).choice(len(X_train), 150, replace=False)
X_small, y_small = X_train.iloc[small_idx], y_train.iloc[small_idx]

small_rows = []
for d in range(1, 9):
    m = poly_pipeline(d, LinearRegression()).fit(X_small, y_small)
    small_rows.append({"degree": d, "train_rmse": rmse(y_small, m.predict(X_small)),
                       "test_rmse": rmse(y_test, m.predict(X_test))})
small_df = pd.DataFrame(small_rows)
print("=== Only 150 training rows ===\n", small_df.round(2).to_string(index=False))

ridge_small = poly_pipeline(8, RidgeCV(alphas=np.logspace(-2, 4, 25))).fit(X_small, y_small)
lasso_small = poly_pipeline(8, LassoCV(cv=5, random_state=SEED)).fit(X_small, y_small)
plain8 = small_df.loc[small_df["degree"] == 8, "test_rmse"].iloc[0]
ridge8, lasso8 = rmse(y_test, ridge_small.predict(X_test)), rmse(y_test, lasso_small.predict(X_test))
print(f"\nDegree 8 test RMSE -> plain: {plain8:.2f} | Ridge: {ridge8:.2f} | Lasso: {lasso8:.2f}")

plt.figure(figsize=(7.5, 4.5))
plt.plot(small_df["degree"], small_df["train_rmse"], "o-", label="Train RMSE")
plt.plot(small_df["degree"], small_df["test_rmse"], "s-", label="Test RMSE")
plt.yscale("log")
plt.xlabel("Polynomial degree")
plt.ylabel("RMSE (lakh, log scale)")
plt.title("Overfitting: train error falls, test error explodes (150 rows)")
plt.legend()
finish("07_overfitting_small_sample")

# %% [markdown]
# ## 10. Compare all models + cross-validation

# %%
res = pd.DataFrame(results).sort_values("test_rmse").reset_index(drop=True)
res.insert(0, "rank", res.index + 1)
print("\n=== FINAL MODEL COMPARISON (sorted by test RMSE) ===")
print(res.round(4).to_string(index=False))
res.round(4).to_csv(BASE / "model_comparison.csv", index=False)

plt.figure(figsize=(9, 5.5))
order = res.sort_values("test_rmse", ascending=False)
plt.barh(order["model"], order["test_rmse"], color="steelblue")
plt.xlabel("Test RMSE (lakh) - lower is better")
plt.title("Model comparison")
finish("08_model_comparison")

best_row = res.iloc[0]
best_name = best_row["model"]
best_model = fitted[best_name]
print(f"\nBest model: {best_name}  (test RMSE {best_row['test_rmse']:.3f}, R2 {best_row['test_r2']:.4f})")

cv = cross_val_score(poly_pipeline(best_degree, Ridge(alpha=best_ridge)), X_train, y_train,
                     cv=5, scoring="r2")
print(f"5-fold cross-validation R2 (Ridge degree {best_degree}): {cv.mean():.4f} +/- {cv.std():.4f}")

pred = best_model.predict(X_test)
sample_idx = np.random.default_rng(SEED).choice(len(y_test), 3000, replace=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(y_test.iloc[sample_idx], pred[sample_idx], s=6, alpha=0.5)
lims = [y_test.min(), y_test.max()]
ax[0].plot(lims, lims, "r--")
ax[0].set_xlabel("Actual price (lakh)")
ax[0].set_ylabel("Predicted price (lakh)")
ax[0].set_title("Actual vs predicted")
sns.histplot(y_test - pred, bins=60, kde=True, ax=ax[1])
ax[1].set_title("Residuals (actual - predicted)")
finish("09_actual_vs_predicted")

# %% [markdown]
# ## 11. Save the best model and predict a new house

# %%
joblib.dump(best_model, BASE / "best_house_price_model.joblib")

new_house = pd.DataFrame([{
    "city": "Vadodara", "area_sqft": 1450, "bedrooms": 3, "bathrooms": 2, "floors": 2,
    "age_years": 5.0, "distance_km": 6.5, "parking": 1, "furnishing": "Semi-Furnished",
    "random_noise": 0.0,
}])
# (no drop_first for a single row: keep all dummies, then keep only the training columns)
new_X = pd.get_dummies(new_house, columns=["city", "furnishing"], dtype=int
                       ).reindex(columns=X.columns, fill_value=0)
print(f"\nPredicted price for the new house: {best_model.predict(new_X)[0]:.2f} lakh")
