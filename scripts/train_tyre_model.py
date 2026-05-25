"""
scripts/train_tyre_model.py

Trains three candidate tyre degradation models on ResidualLapTime and
selects the best by validation RMSE.

Models:
    A: Ridge regression with natural cubic spline in TyreLife
    B: LightGBM
    C: MLP (scikit-learn MLPRegressor)

Output:
    models/tyre_model.pkl     — winning model + metadata
    models/tyre_model_eval.csv — RMSE + MAE for all three on val and test
    models/tyre_model_importance.csv — feature importances (LightGBM only)

Usage:
    python scripts/train_tyre_model.py
"""
import sys, os, warnings, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import RandomizedSearchCV
from scipy.interpolate import make_interp_spline

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    print("LightGBM not installed. Run: pip install lightgbm --break-system-packages")
    HAS_LGB = False

from config import DATA_DIR, MODELS_DIR

os.makedirs(MODELS_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
dataset_path = os.path.join(DATA_DIR, 'tyre_model_dataset.csv')
df = pd.read_csv(dataset_path)

TARGET  = 'ResidualLapTime'
FEATURES_NUM = ['TyreLife', 'CompoundRank', 'WheelEra', 'StintNumber',
                'FuelLoad_kg', 'GapForReg', 'TeamStrengthRatio', 'ConstructorPos']
FEATURES_CAT = ['TrackLayout']

# Drop rows with any missing feature or target
keep_cols = FEATURES_NUM + FEATURES_CAT + [TARGET, 'Split']
df = df[keep_cols].dropna()

train = df[df['Split'] == 'train'].copy()
val   = df[df['Split'] == 'val'].copy()
test  = df[df['Split'] == 'test'].copy()

print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")

X_train = train[FEATURES_NUM + FEATURES_CAT]
y_train = train[TARGET].values
X_val   = val[FEATURES_NUM + FEATURES_CAT]
y_val   = val[TARGET].values
X_test  = test[FEATURES_NUM + FEATURES_CAT]
y_test  = test[TARGET].values

# ── Spline basis expansion for TyreLife ───────────────────────────────────────
# Natural cubic spline with knots at 5th, 25th, 50th, 75th, 90th percentiles
KNOT_QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.90]
age_train = train['TyreLife'].values
knots = np.quantile(age_train, KNOT_QUANTILES)
print(f"Spline knots at TyreLife: {np.round(knots, 1)}")

def make_spline_features(age_array, knots):
    """Natural cubic spline basis: age + (age-k)^3_+ for each knot."""
    age = np.array(age_array).reshape(-1, 1)
    basis = [age]
    for k in knots:
        basis.append(np.maximum(0, age - k) ** 3)
    return np.hstack(basis)

X_spline_train = make_spline_features(train['TyreLife'], knots)
X_spline_val   = make_spline_features(val['TyreLife'],   knots)
X_spline_test  = make_spline_features(test['TyreLife'],  knots)

# One-hot encode TrackLayout for Ridge
track_enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
track_enc.fit(train[['TrackLayout']])

def make_ridge_X(df_subset, spline_basis):
    track_ohe = track_enc.transform(df_subset[['TrackLayout']])
    other_num = df_subset[['CompoundRank', 'WheelEra', 'StintNumber',
                            'FuelLoad_kg', 'GapForReg',
                            'TeamStrengthRatio', 'ConstructorPos']].values
    return np.hstack([spline_basis, other_num, track_ohe])

Xr_train = make_ridge_X(train, X_spline_train)
Xr_val   = make_ridge_X(val,   X_spline_val)
Xr_test  = make_ridge_X(test,  X_spline_test)

# Scale for Ridge and MLP
scaler = StandardScaler()
Xr_train_sc = scaler.fit_transform(Xr_train)
Xr_val_sc   = scaler.transform(Xr_val)
Xr_test_sc  = scaler.transform(Xr_test)

# ── Model A: Ridge with splines ───────────────────────────────────────────────
print("\nFitting Ridge regression with natural cubic spline...")
from sklearn.model_selection import cross_val_score
alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
best_alpha, best_cv = None, float('inf')
for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    cv_rmse = np.sqrt(-cross_val_score(ridge, Xr_train_sc, y_train,
                                        scoring='neg_mean_squared_error',
                                        cv=5).mean())
    if cv_rmse < best_cv:
        best_cv, best_alpha = cv_rmse, alpha

ridge_model = Ridge(alpha=best_alpha)
ridge_model.fit(Xr_train_sc, y_train)
ridge_val_pred  = ridge_model.predict(Xr_val_sc)
ridge_test_pred = ridge_model.predict(Xr_test_sc)
ridge_val_rmse  = np.sqrt(mean_squared_error(y_val,  ridge_val_pred))
ridge_val_mae   = mean_absolute_error(y_val,   ridge_val_pred)
ridge_test_rmse = np.sqrt(mean_squared_error(y_test, ridge_test_pred))
ridge_test_mae  = mean_absolute_error(y_test,  ridge_test_pred)
print(f"Ridge (alpha={best_alpha}): val RMSE={ridge_val_rmse:.4f}s  "
      f"val MAE={ridge_val_mae:.4f}s  test RMSE={ridge_test_rmse:.4f}s")

# ── Model B: LightGBM ─────────────────────────────────────────────────────────
lgb_val_rmse, lgb_test_rmse = float('inf'), float('inf')
lgb_model = None
if HAS_LGB:
    print("\nFitting LightGBM...")
    X_lgb_train = train[FEATURES_NUM + FEATURES_CAT].copy()
    X_lgb_val   = val[FEATURES_NUM + FEATURES_CAT].copy()
    X_lgb_test  = test[FEATURES_NUM + FEATURES_CAT].copy()

    # LightGBM handles categoricals natively
    for df_ in [X_lgb_train, X_lgb_val, X_lgb_test]:
        df_['TrackLayout'] = df_['TrackLayout'].astype('category')

    lgb_train_ds = lgb.Dataset(X_lgb_train, label=y_train)
    lgb_val_ds   = lgb.Dataset(X_lgb_val,   label=y_val,   reference=lgb_train_ds)

    params = {
        'objective':       'regression',
        'metric':          'rmse',
        'learning_rate':   0.05,
        'num_leaves':      64,
        'min_child_samples': 20,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq':    5,
        'reg_alpha':       0.1,
        'reg_lambda':      1.0,
        'verbose':         -1,
    }
    callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    lgb_model = lgb.train(
        params, lgb_train_ds,
        num_boost_round=1000,
        valid_sets=[lgb_val_ds],
        callbacks=callbacks,
    )
    lgb_val_pred  = lgb_model.predict(X_lgb_val)
    lgb_test_pred = lgb_model.predict(X_lgb_test)
    lgb_val_rmse  = np.sqrt(mean_squared_error(y_val,  lgb_val_pred))
    lgb_val_mae   = mean_absolute_error(y_val,   lgb_val_pred)
    lgb_test_rmse = np.sqrt(mean_squared_error(y_test, lgb_test_pred))
    lgb_test_mae  = mean_absolute_error(y_test,  lgb_test_pred)
    print(f"LightGBM: val RMSE={lgb_val_rmse:.4f}s  val MAE={lgb_val_mae:.4f}s  "
          f"test RMSE={lgb_test_rmse:.4f}s")

    # Feature importances
    imp_df = pd.DataFrame({
        'feature': lgb_model.feature_name(),
        'importance': lgb_model.feature_importance(importance_type='gain'),
    }).sort_values('importance', ascending=False)
    imp_df.to_csv(os.path.join(MODELS_DIR, 'tyre_model_importance.csv'), index=False)
    print("\nTop 10 LightGBM feature importances:")
    print(imp_df.head(10).to_string(index=False))

# ── Model C: MLP ─────────────────────────────────────────────────────────────
print("\nFitting MLP...")
mlp_model = MLPRegressor(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    alpha=0.01,           # L2 regularisation
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
    verbose=False,
)
mlp_model.fit(Xr_train_sc, y_train)
mlp_val_pred  = mlp_model.predict(Xr_val_sc)
mlp_test_pred = mlp_model.predict(Xr_test_sc)
mlp_val_rmse  = np.sqrt(mean_squared_error(y_val,  mlp_val_pred))
mlp_val_mae   = mean_absolute_error(y_val,   mlp_val_pred)
mlp_test_rmse = np.sqrt(mean_squared_error(y_test, mlp_test_pred))
mlp_test_mae  = mean_absolute_error(y_test,  mlp_test_pred)
print(f"MLP: val RMSE={mlp_val_rmse:.4f}s  val MAE={mlp_val_mae:.4f}s  "
      f"test RMSE={mlp_test_rmse:.4f}s")

# ── Select best model ─────────────────────────────────────────────────────────
results = {
    'Ridge': (ridge_val_rmse, ridge_test_rmse, ridge_val_mae, ridge_test_mae),
    'LightGBM': (lgb_val_rmse, lgb_test_rmse,
                 mean_absolute_error(y_val, lgb_val_pred) if HAS_LGB else float('inf'),
                 mean_absolute_error(y_test, lgb_test_pred) if HAS_LGB else float('inf')),
    'MLP': (mlp_val_rmse, mlp_test_rmse, mlp_val_mae, mlp_test_mae),
}
best_name = min(results, key=lambda k: results[k][0])
print(f"\nBest model by val RMSE: {best_name} ({results[best_name][0]:.4f}s)")

# ── Save evaluation ───────────────────────────────────────────────────────────
eval_rows = []
for name, (vr, tr, vm, tm) in results.items():
    eval_rows.append({'model': name, 'val_rmse': vr, 'val_mae': vm,
                      'test_rmse': tr, 'test_mae': tm})
pd.DataFrame(eval_rows).to_csv(
    os.path.join(MODELS_DIR, 'tyre_model_eval.csv'), index=False)

# ── Save winning model ────────────────────────────────────────────────────────
model_bundle = {
    'model_name':   best_name,
    'knots':        knots,
    'scaler':       scaler if best_name in ('Ridge', 'MLP') else None,
    'track_enc':    track_enc if best_name in ('Ridge', 'MLP') else None,
    'ridge_model':  ridge_model if best_name == 'Ridge' else None,
    'lgb_model':    lgb_model if best_name == 'LightGBM' else None,
    'mlp_model':    mlp_model if best_name == 'MLP' else None,
    'features_num': FEATURES_NUM,
    'features_cat': FEATURES_CAT,
    'val_rmse':     results[best_name][0],
    'test_rmse':    results[best_name][1],
}

model_path = os.path.join(MODELS_DIR, 'tyre_model.pkl')
with open(model_path, 'wb') as f_out:
    pickle.dump(model_bundle, f_out)
print(f"\nSaved {model_path}")
print(f"Summary: {best_name}  val_RMSE={results[best_name][0]:.4f}s  "
      f"test_RMSE={results[best_name][1]:.4f}s")
