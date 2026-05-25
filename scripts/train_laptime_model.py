"""
scripts/train_laptime_model.py

Trains and evaluates lap time prediction models.
Target: GapToPole_sec = LapTime_sec - PoleTime_sec

Models: XGBoost, LightGBM, MLP, Ensemble
Tuning: Optuna (50 trials per model)
Output: models/laptime_model.pkl + full evaluation report
"""
import sys, os, warnings, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              r2_score, median_absolute_error)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor

try:
    import xgboost as xgb; HAS_XGB = True
except ImportError:
    HAS_XGB = False; print("pip install xgboost --break-system-packages")
try:
    import lightgbm as lgb; HAS_LGB = True
except ImportError:
    HAS_LGB = False; print("pip install lightgbm --break-system-packages")
try:
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False; print("pip install optuna --break-system-packages")

from config import DATA_DIR, MODELS_DIR
os.makedirs(MODELS_DIR, exist_ok=True)

TARGET   = 'GapToPole_sec'
CAT_COLS = ['Driver', 'Team', 'RaceName']
BOOL_COLS = ['FreshTyre','IsWet',
             'IsLeader','PitInThisLap',
             'PitOutThisLap','WheelEra']
# Removed: InDirtyAir (replaced by GapBehind + LapDelta_behind features)
# Removed: ts_green/sc/vsc/red (all laps are green after filter)
NUM_COLS = [
    'LapFraction',           # race progression [0,1]
    'TotalLaps_f',           # race distance
    'PoleTime_sec',          # circuit speed + weekend grip
    # Tyre degradation
    'TyreLife','TyreLifeSq','NormWear','CompoundRank','StintNum',
    # Physics
    'FuelLoad_kg',
    # Traffic — ahead and behind
    'GapCapped','Position',
    'GapBehind_capped',        # gap from car behind (pressure signal)
    'LapDelta_behind_1',       # LapStart_s delta vs car behind, 1 lap ago
    'LapDelta_behind_2',       # 2 laps ago
    'LapDelta_behind_3',       # 3 laps ago
    'LapDelta_behind_4',       # 4 laps ago
    'LapDelta_behind_5',       # 5 laps ago
    # Car-ahead pace signals (dirty air / slipstream)
    'LapDelta_ahead_1',        # LapStart_s delta vs car ahead, 1 lap ago
    'LapDelta_ahead_2',        # 2 laps ago
    'LapDelta_ahead_3',        # 3 laps ago
    'LapDelta_ahead_4',        # 4 laps ago
    'LapDelta_ahead_5',        # 5 laps ago
    # Driver/car quality
    'DriverPtsBefore','TeamPtsBefore','DriverChampPos','ConstructorPos',
    'Season',
    # Rolling pace (gap-corrected, lagged)
    # Roll3MeanGap dropped — near-collinear with LastGapToPole
    'LastGapToPole',         # previous lap gap to pole
    'LastGapDeviation',      # LastGapToPole - StintBaseGap (deviation from expected)
    'Roll5Std',              # pace consistency (variance signal)
    'StintBaseGap',          # fresh-tyre baseline on this compound
    # Speed traps: use PREVIOUS lap values to avoid leakage
    # (in simulation we won't have current-lap telemetry)
    'LastSpeedST_z',         # previous lap speed trap
    'LastSpeedI2_z',         # previous lap sector 2 speed
]

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(os.path.join(DATA_DIR, 'laptime_model_dataset.csv'),
                 low_memory=False)
df[TARGET] = pd.to_numeric(df[TARGET], errors='coerce')
df = df[df[TARGET].between(-5, 180)]  # reasonable gap to pole

# Encode categoricals
label_encoders = {}
for col in CAT_COLS:
    if col not in df.columns: continue
    le = LabelEncoder()
    df[f'{col}_enc'] = le.fit_transform(df[col].astype(str).fillna('UNK'))
    label_encoders[col] = le

NUM_COLS  = [c for c in NUM_COLS  if c in df.columns]
BOOL_COLS = [c for c in BOOL_COLS if c in df.columns]
CAT_ENC   = [f'{c}_enc' for c in CAT_COLS if f'{c}_enc' in df.columns]
ALL_FEATS = NUM_COLS + BOOL_COLS + CAT_ENC

# Filter: remove wet laps, pit laps, and timing outliers only.
# Keep SC/VSC laps — those are modelled via ts_sc/ts_vsc boolean features.
clean_mask = (
    (df['IsWet'] == 0) &                          # no wet tyres
    (~df['PitInThisLap'].astype(bool)) &          # no pit-in laps
    (~df['PitOutThisLap'].astype(bool)) &         # no pit-out laps
    df.get('IsAccurate', pd.Series(True, index=df.index)).astype(bool) &
    ~df.get('Deleted', pd.Series(False, index=df.index)).astype(bool) &
    (df[TARGET] >= 0) &                           # remove timing errors
    (df[TARGET] <= 120)                           # remove retired/lapped cars
)
train = df[(df['Split']=='train') & clean_mask].copy()
val   = df[(df['Split']=='val')   & clean_mask].copy()
test  = df[(df['Split']=='test')  & clean_mask].copy()
print(f"After filter — Train:{len(train):,}  Val:{len(val):,}  Test:{len(test):,}")

X_tr = train[ALL_FEATS].fillna(-999)
y_tr = train[TARGET].values
X_val = val[ALL_FEATS].fillna(-999)
y_val = val[TARGET].values
X_te  = test[ALL_FEATS].fillna(-999)
y_te  = test[TARGET].values

print(f"Train:{len(X_tr):,}  Val:{len(X_val):,}  Test:{len(X_te):,}")
print(f"Features: {len(ALL_FEATS)}")

def report(y_true, y_pred, label):
    m = {
        'label': label,
        'rmse':  float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae':   float(mean_absolute_error(y_true, y_pred)),
        'r2':    float(r2_score(y_true, y_pred)),
        'medae': float(median_absolute_error(y_true, y_pred)),
    }
    print(f"  {label}: RMSE={m['rmse']:.4f}s  MAE={m['mae']:.4f}s  "
          f"R²={m['r2']:.4f}  MedAE={m['medae']:.4f}s")
    return m

all_results = []
models = {}

# ── LightGBM ──────────────────────────────────────────────────────────────────
if HAS_LGB:
    print("\n=== LightGBM ===")
    cat_feats_lgb = CAT_ENC  # encoded as int, LGB handles natively

    if HAS_OPTUNA:
        def lgb_obj(trial):
            p = {
                'objective':        'regression',
                'metric':           'rmse',
                'verbosity':        -1,
                'learning_rate':    trial.suggest_float('lr',0.01,0.3,log=True),
                'num_leaves':       trial.suggest_int('leaves',31,256),
                'min_child_samples':trial.suggest_int('mcs',5,100),
                'feature_fraction': trial.suggest_float('ff',0.5,1.0),
                'bagging_fraction': trial.suggest_float('bf',0.5,1.0),
                'bagging_freq':     5,
                'reg_alpha':        trial.suggest_float('ra',1e-4,10,log=True),
                'reg_lambda':       trial.suggest_float('rl',1e-4,10,log=True),
                'max_depth':        trial.suggest_int('md',-1,12),
            }
            ds_tr = lgb.Dataset(X_tr, y_tr)
            ds_vl = lgb.Dataset(X_val, y_val, reference=ds_tr)
            cb = [lgb.early_stopping(30,verbose=False),
                  lgb.log_evaluation(-1)]
            m = lgb.train(p, ds_tr, 1000, valid_sets=[ds_vl], callbacks=cb)
            pred = m.predict(X_val)
            return float(np.sqrt(mean_squared_error(y_val, pred)))

        study = optuna.create_study(direction='minimize')
        study.optimize(lgb_obj, n_trials=50, show_progress_bar=True)
        best_lgb_params = study.best_params
        print(f"  Best params: {best_lgb_params}")
    else:
        best_lgb_params = {
            'lr':0.05,'leaves':128,'mcs':20,'ff':0.8,'bf':0.8,'ra':0.1,'rl':1.0,'md':-1}

    final_params = {
        'objective':'regression','metric':'rmse','verbosity':-1,
        'learning_rate': best_lgb_params.get('lr',0.05),
        'num_leaves':    best_lgb_params.get('leaves',128),
        'min_child_samples': best_lgb_params.get('mcs',20),
        'feature_fraction':  best_lgb_params.get('ff',0.8),
        'bagging_fraction':  best_lgb_params.get('bf',0.8),
        'bagging_freq': 5,
        'reg_alpha':    best_lgb_params.get('ra',0.1),
        'reg_lambda':   best_lgb_params.get('rl',1.0),
        'max_depth':    best_lgb_params.get('md',-1),
    }
    ds_tr = lgb.Dataset(X_tr, y_tr)
    ds_vl = lgb.Dataset(X_val, y_val, reference=ds_tr)
    cb = [lgb.early_stopping(50,verbose=False), lgb.log_evaluation(-1)]
    lgb_model = lgb.train(final_params, ds_tr, 2000,
                           valid_sets=[ds_vl], callbacks=cb)

    pred_val = lgb_model.predict(X_val)
    pred_te  = lgb_model.predict(X_te)
    r_val = report(y_val, pred_val, 'LGB val')
    r_te  = report(y_te,  pred_te,  'LGB test')
    all_results += [{'model':'LightGBM','split':'val',**r_val},
                    {'model':'LightGBM','split':'test',**r_te}]
    models['LightGBM'] = {'model': lgb_model,
                          'val_rmse': r_val['rmse'],
                          'pred_val': pred_val, 'pred_te': pred_te}

    imp = pd.DataFrame({'feature': lgb_model.feature_name(),
                        'importance': lgb_model.feature_importance('gain')
                        }).sort_values('importance',ascending=False)
    print("\nTop 15 features:")
    print(imp.head(15).to_string(index=False))
    imp.to_csv(os.path.join(MODELS_DIR,'laptime_feature_importance.csv'),index=False)

# ── XGBoost ───────────────────────────────────────────────────────────────────
if HAS_XGB:
    print("\n=== XGBoost ===")

    if HAS_OPTUNA:
        def xgb_obj(trial):
            p = dict(
                n_estimators     = trial.suggest_int('ne',300,2000),
                max_depth        = trial.suggest_int('md',3,10),
                learning_rate    = trial.suggest_float('lr',0.01,0.3,log=True),
                subsample        = trial.suggest_float('ss',0.5,1.0),
                colsample_bytree = trial.suggest_float('cs',0.5,1.0),
                min_child_weight = trial.suggest_int('mcw',1,30),
                reg_alpha        = trial.suggest_float('ra',1e-4,10,log=True),
                reg_lambda       = trial.suggest_float('rl',1e-4,10,log=True),
                tree_method='hist', device='cpu',
                eval_metric='rmse', early_stopping_rounds=30,
                verbosity=0,
            )
            m = xgb.XGBRegressor(**p)
            m.fit(X_tr, y_tr,
                  eval_set=[(X_val,y_val)], verbose=False)
            pred = m.predict(X_val)
            return float(np.sqrt(mean_squared_error(y_val, pred)))

        study_xgb = optuna.create_study(direction='minimize')
        study_xgb.optimize(xgb_obj, n_trials=50, show_progress_bar=True)
        bp = study_xgb.best_params
    else:
        bp = dict(n_estimators=1000,max_depth=6,learning_rate=0.05,
                  subsample=0.8,colsample_bytree=0.8,min_child_weight=5,
                  reg_alpha=0.1,reg_lambda=1.0)

    xgb_model = xgb.XGBRegressor(
        **{k:v for k,v in bp.items()},
        tree_method='hist', device='cpu',
        eval_metric='rmse', early_stopping_rounds=50, verbosity=0)
    xgb_model.fit(X_tr, y_tr,
                  eval_set=[(X_val,y_val)], verbose=False)

    pred_val = xgb_model.predict(X_val)
    pred_te  = xgb_model.predict(X_te)
    r_val = report(y_val, pred_val, 'XGB val')
    r_te  = report(y_te,  pred_te,  'XGB test')
    all_results += [{'model':'XGBoost','split':'val',**r_val},
                    {'model':'XGBoost','split':'test',**r_te}]
    models['XGBoost'] = {'model': xgb_model,
                         'val_rmse': r_val['rmse'],
                         'pred_val': pred_val, 'pred_te': pred_te}

# ── MLP ───────────────────────────────────────────────────────────────────────
print("\n=== MLP ===")
scaler = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_tr)
X_val_sc = scaler.transform(X_val)
X_te_sc  = scaler.transform(X_te)

mlp = MLPRegressor(
    hidden_layer_sizes=(256,128,64),
    activation='relu', solver='adam',
    alpha=0.001, learning_rate_init=0.001,
    max_iter=500, early_stopping=True,
    validation_fraction=0.1, n_iter_no_change=20,
    random_state=42, verbose=False)
mlp.fit(X_tr_sc, y_tr)

pred_val = mlp.predict(X_val_sc)
pred_te  = mlp.predict(X_te_sc)
r_val = report(y_val, pred_val, 'MLP val')
r_te  = report(y_te,  pred_te,  'MLP test')
all_results += [{'model':'MLP','split':'val',**r_val},
                {'model':'MLP','split':'test',**r_te}]
models['MLP'] = {'model': mlp, 'scaler': scaler,
                 'val_rmse': r_val['rmse'],
                 'pred_val': pred_val, 'pred_te': pred_te}

# ── Ensemble ──────────────────────────────────────────────────────────────────
print("\n=== Ensemble (equal weight) ===")
avail = [k for k in ['LightGBM','XGBoost','MLP'] if k in models]
ens_val = np.mean([models[k]['pred_val'] for k in avail], axis=0)
ens_te  = np.mean([models[k]['pred_te']  for k in avail], axis=0)
r_val = report(y_val, ens_val, 'Ensemble val')
r_te  = report(y_te,  ens_te,  'Ensemble test')
all_results += [{'model':'Ensemble','split':'val',**r_val},
                {'model':'Ensemble','split':'test',**r_te}]

# ── Residual analysis ─────────────────────────────────────────────────────────
print("\n=== Residual Analysis (best model on val) ===")
best_name = min(
    {k:v for k,v in models.items()}, key=lambda k: models[k]['val_rmse'])
print(f"Best model: {best_name}")
best_pred_val = models[best_name]['pred_val']
val_df = val.copy()
val_df['pred']  = best_pred_val
val_df['resid'] = val_df[TARGET] - val_df['pred']

print("\nRMSE by CompoundRank:")
for rank in sorted(val_df['CompoundRank'].dropna().unique()):
    sub = val_df[val_df['CompoundRank']==rank]['resid']
    rmse = np.sqrt((sub**2).mean())
    print(f"  Rank {rank:.0f}: RMSE={rmse:.4f}s  n={len(sub)}")

print("\nRMSE by TrackStatus:")
for ts_col in ['ts_green','ts_sc','ts_vsc']:
    if ts_col in val_df.columns:
        sub = val_df[val_df[ts_col]==1]['resid']
        if len(sub):
            rmse = np.sqrt((sub**2).mean())
            print(f"  {ts_col}: RMSE={rmse:.4f}s  n={len(sub)}")

print("\nRMSE by TyreLife bucket:")
val_df['tyre_bucket'] = pd.cut(val_df['TyreLife'],
    bins=[0,5,15,25,40,100], labels=['0-5','5-15','15-25','25-40','40+'])
for bucket in ['0-5','5-15','15-25','25-40','40+']:
    sub = val_df[val_df['tyre_bucket']==bucket]['resid']
    if len(sub):
        rmse = np.sqrt((sub**2).mean())
        print(f"  {bucket}: RMSE={rmse:.4f}s  n={len(sub)}")

# ── Save ──────────────────────────────────────────────────────────────────────
eval_df = pd.DataFrame(all_results)
eval_df.to_csv(os.path.join(MODELS_DIR,'laptime_model_eval.csv'), index=False)
print(f"\n=== Summary ===")
print(eval_df.pivot(index='model', columns='split',
                    values='rmse').round(4).to_string())

bundle = {
    'best_model_name': best_name,
    'label_encoders':  label_encoders,
    'all_features':    ALL_FEATS,
    'models':          {k: {'model': v['model'],
                            'scaler': v.get('scaler'),
                            'val_rmse': v['val_rmse']}
                        for k,v in models.items()},
}
with open(os.path.join(MODELS_DIR,'laptime_model.pkl'),'wb') as f:
    pickle.dump(bundle, f)
# ── Residual sigma model (heteroskedastic noise) ──────────────────────────────
# Predicts |residual| so the simulator can draw lap time noise from N(0, sigma^2)
# where sigma is predicted per lap from the same features.
print("\n=== Residual sigma model ===")
val_df_sigma = val.copy()
val_df_sigma['residual'] = y_val - best_pred_val
val_df_sigma['abs_resid'] = val_df_sigma['residual'].abs()

# LightGBM to predict |residual| — same features as lap time model
import lightgbm as lgb_sigma
X_tr_sigma = train[ALL_FEATS].values.astype(float)
y_tr_sigma = (train[TARGET].values - 
              models[best_name]['model'].predict(X_tr_sigma)).reshape(-1).__abs__()
X_val_sigma = val[ALL_FEATS].values.astype(float)

sigma_model = lgb_sigma.LGBMRegressor(
    n_estimators=200, learning_rate=0.05, num_leaves=31,
    min_child_samples=20, random_state=42, verbose=-1)
sigma_model.fit(X_tr_sigma, y_tr_sigma,
                eval_set=[(X_val_sigma, val_df_sigma['abs_resid'].values)],
                callbacks=[lgb_sigma.early_stopping(20, verbose=False),
                           lgb_sigma.log_evaluation(period=-1)])

sigma_pred_val = sigma_model.predict(X_val_sigma)
from sklearn.metrics import r2_score
sigma_r2  = r2_score(val_df_sigma['abs_resid'], sigma_pred_val)
sigma_corr = np.corrcoef(val_df_sigma['abs_resid'], sigma_pred_val)[0,1]
print(f"  Sigma model R²={sigma_r2:.4f}  corr={sigma_corr:.4f}")
print(f"  Mean predicted sigma: {sigma_pred_val.mean():.3f}s")
print(f"  Mean actual |resid|:  {val_df_sigma['abs_resid'].mean():.3f}s")
if sigma_r2 > 0.05:
    print("  Using heteroskedastic sigma model in simulation.")
    use_sigma_model = True
else:
    print("  R² too low — using constant sigma (global std of residuals).")
    use_sigma_model = False
global_sigma = float(val_df_sigma['abs_resid'].mean())

print(f"\nSaved: {os.path.join(MODELS_DIR,'laptime_model.pkl')}")