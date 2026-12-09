#Attempt #2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


sns.set_style("whitegrid")


data = pd.read_csv('CSV_files/EA_sports_model_ready.csv')
data = data.sort_values(['year', 'date']).reset_index(drop=True)

# Drop cold-start rows with no prior installment so all rows have lagged history
data = data.dropna(subset=['prev_game_sales']).reset_index(drop=True)

# Drop identifier/date columns and target-time columns to prevent leakage
drop_cols = ['clean_name', 'date', 'america', 'europe', 'japan', 'other', 'critic', 'total']
feature_cols = [c for c in data.columns if c not in drop_cols]
cat_cols = ['franchise', 'developer']
num_cols = [c for c in feature_cols if c not in cat_cols]


def evaluate_predictions(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:<26} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.3f}")


# --- Expanding-Window Walk-Forward Validation (2010-2018) ---
test_years = sorted(data.loc[data['year'] >= 2010, 'year'].unique())

oof_records = []
for yr in test_years:
    train_mask = data['year'] < yr
    test_mask = data['year'] == yr

    X_train = data.loc[train_mask, feature_cols].copy()
    y_train = data.loc[train_mask, 'total']
    X_test = data.loc[test_mask, feature_cols].copy()
    y_test = data.loc[test_mask, 'total']

    # Native categorical handling fit strictly on training fold categories
    X_train_xgb = X_train.copy()
    X_test_xgb = X_test.copy()
    for col in cat_cols:
        X_train_xgb[col] = pd.Categorical(X_train_xgb[col])
        X_test_xgb[col] = (
            X_test_xgb[col]
            .where(X_test_xgb[col].isin(X_train_xgb[col].cat.categories))
            .astype(X_train_xgb[col].dtype)
        )

    # Regularized XGBoost for small sample size
    xgb_model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.04,
        max_depth=3,
        min_child_weight=1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.5,
        enable_categorical=True,
        random_state=42,
    )
    xgb_model.fit(X_train_xgb, y_train)
    xgb_pred = xgb_model.predict(X_test_xgb)

    # Regularized linear benchmark (Ridge)
    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ])
    ridge_model = Pipeline([
        ('prep', preprocessor),
        ('model', Ridge(alpha=10.0)),
    ])
    ridge_model.fit(X_train, y_train)
    ridge_pred = ridge_model.predict(X_test)

    fold_df = pd.DataFrame({
        'clean_name': data.loc[test_mask, 'clean_name'].values,
        'franchise': data.loc[test_mask, 'franchise'].values,
        'year': data.loc[test_mask, 'year'].values,
        'actual': y_test.values,
        'naive_pred': data.loc[test_mask, 'prev_game_sales'].values,
        'xgb_pred': xgb_pred,
        'ridge_pred': ridge_pred,
    })
    oof_records.append(fold_df)

results = pd.concat(oof_records, ignore_index=True)

print(f"Walk-forward out-of-time results ({test_years[0]}-{test_years[-1]}, n={len(results)}):")
evaluate_predictions("Naive (prev_game_sales)", results['actual'], results['naive_pred'])
evaluate_predictions("XGBoost (regularized)", results['actual'], results['xgb_pred'])
evaluate_predictions("Ridge (alpha=10)", results['actual'], results['ridge_pred'])

print("\nPer-franchise walk-forward MAE:")
for fr, grp in results.groupby('franchise'):
    xgb_mae = mean_absolute_error(grp['actual'], grp['xgb_pred'])
    ridge_mae = mean_absolute_error(grp['actual'], grp['ridge_pred'])
    naive_mae = mean_absolute_error(grp['actual'], grp['naive_pred'])
    print(f"  {fr:<16} n={len(grp):2d} | Naive: {naive_mae:.2f} | XGB: {xgb_mae:.2f} | Ridge: {ridge_mae:.2f}")

# Create a scatter plot of Actual vs. Predicted walk-forward values
plt.figure(figsize=(8, 6))
sns.scatterplot(x=results['actual'], y=results['xgb_pred'], alpha=0.65, color='blue', label='XGBoost (reg)')
sns.scatterplot(x=results['actual'], y=results['ridge_pred'], alpha=0.65, color='green', marker='^', label='Ridge')

# Plot the "Perfect Prediction" line (y = x)
min_val = min(results['actual'].min(), results['xgb_pred'].min(), results['ridge_pred'].min())
max_val = max(results['actual'].max(), results['xgb_pred'].max(), results['ridge_pred'].max())
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Perfect (y = x)')

plt.title('Walk-Forward Actual vs. Predicted Sales (2010-2018)')
plt.xlabel('Actual Sales (M)')
plt.ylabel('Predicted Sales (M)')
plt.legend()
plt.tight_layout()
plt.show()