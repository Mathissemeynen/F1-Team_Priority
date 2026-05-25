"""
scripts/train_overtake_model.py

Trains overtake probability model.
Target: OvertakeOccurred (binary)
Output: models/overtake_model.pkl
"""
import sys, os, warnings, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.metrics import (roc_auc_score, brier_score_loss,
                              average_precision_score, log_loss)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

try:
    import lightgbm as lgb; HAS_LGB = True
except ImportError:
    HAS_LGB = False
try:
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

from config import DATA_DIR, MODELS_DIR
os.makedirs(MODELS_DIR, exist_ok=True)

TARGET = 'OvertakeOccurred'
FEATURES = ['PaceDelta','RollingPaceDelta','GapToAhead','TyreDelta',
            'ChampPosDelta','LapFraction','WheelEra','Season_f','CircuitOTRate']

df = pd.read_csv(os.path.join(DATA_DIR, 'overtake_dataset.csv'))
# Exclude 2026: overtaking patterns not comparable to previous regulations
if 'Season' in df.columns:
    df = df[df['Season'].astype(int) <= 2025].copy()
df = df.dropna(subset=['PaceDelta','GapToAhead'])

# Split by race (stratified by season)
rng = np.random.default_rng(42)
# Split column already exists in overtake_dataset.csv — use it directly

train = df[df['Split']=='train']
val   = df[df['Split']=='val']
test  = df[df['Split']=='test']

X_tr  = train[FEATURES].fillna(0)
y_tr  = train[TARGET].values
X_val = val[FEATURES].fillna(0)
y_val = val[TARGET].values
X_te  = test[FEATURES].fillna(0)
y_te  = test[TARGET].values

print(f"Train:{len(X_tr):,}  Val:{len(X_val):,}  Test:{len(X_te):,}")
print(f"Base rate: {y_tr.mean()*100:.2f}%")

def report(y_true, y_prob, label):
    auc   = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ap    = average_precision_score(y_true, y_prob)
    ll    = log_loss(y_true, y_prob)
    print(f"  {label}: AUC={auc:.4f}  Brier={brier:.4f}  "
          f"AP={ap:.4f}  LogLoss={ll:.4f}")
    return {'auc':auc,'brier':brier,'ap':ap,'logloss':ll}

all_results = []
models_dict = {}

# Baseline: logistic regression
print("\n=== Logistic Regression (baseline) ===")
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
lr = LogisticRegression(max_iter=500, C=1.0)
lr.fit(sc.fit_transform(X_tr), y_tr)
p_val = lr.predict_proba(sc.transform(X_val))[:,1]
p_te  = lr.predict_proba(sc.transform(X_te))[:,1]
rv = report(y_val, p_val, 'LR val')
rt = report(y_te,  p_te,  'LR test')
all_results += [{'model':'LR','split':'val',**rv},
                {'model':'LR','split':'test',**rt}]
models_dict['LR'] = {'model':lr,'scaler':sc,'val_auc':rv['auc'],
                     'pred_val':p_val,'pred_te':p_te}

# LightGBM
if HAS_LGB:
    print("\n=== LightGBM ===")
    if HAS_OPTUNA:
        def obj(trial):
            p = {
                'objective':'binary','metric':'auc','verbosity':-1,
                'learning_rate': trial.suggest_float('lr',0.01,0.3,log=True),
                'num_leaves':    trial.suggest_int('nl',16,128),
                'min_child_samples': trial.suggest_int('mcs',5,100),
                'feature_fraction':  trial.suggest_float('ff',0.5,1.0),
                'bagging_fraction':  trial.suggest_float('bf',0.5,1.0),
                'bagging_freq': 5,
                'reg_alpha':    trial.suggest_float('ra',1e-4,10,log=True),
                'reg_lambda':   trial.suggest_float('rl',1e-4,10,log=True),
                'scale_pos_weight': (y_tr==0).sum()/(y_tr==1).sum(),
            }
            ds = lgb.Dataset(X_tr, y_tr)
            dv = lgb.Dataset(X_val, y_val, reference=ds)
            cb = [lgb.early_stopping(30,verbose=False),lgb.log_evaluation(-1)]
            m  = lgb.train(p,ds,500,valid_sets=[dv],callbacks=cb)
            return roc_auc_score(y_val, m.predict(X_val))

        study = optuna.create_study(direction='maximize')
        study.optimize(obj, n_trials=50, show_progress_bar=True)
        bp = study.best_params
    else:
        bp = {'lr':0.05,'nl':64,'mcs':20,'ff':0.8,'bf':0.8,'ra':0.1,'rl':1.0}

    final_p = {
        'objective':'binary','metric':'auc','verbosity':-1,
        'learning_rate': bp.get('lr',0.05),
        'num_leaves':    bp.get('nl',64),
        'min_child_samples': bp.get('mcs',20),
        'feature_fraction':  bp.get('ff',0.8),
        'bagging_fraction':  bp.get('bf',0.8),
        'bagging_freq': 5,
        'reg_alpha':    bp.get('ra',0.1),
        'reg_lambda':   bp.get('rl',1.0),
        'scale_pos_weight': (y_tr==0).sum()/(y_tr==1).sum(),
    }
    ds = lgb.Dataset(X_tr, y_tr)
    dv = lgb.Dataset(X_val, y_val, reference=ds)
    cb = [lgb.early_stopping(50,verbose=False),lgb.log_evaluation(-1)]
    lgb_m = lgb.train(final_p,ds,2000,valid_sets=[dv],callbacks=cb)

    p_val = lgb_m.predict(X_val)
    p_te  = lgb_m.predict(X_te)
    rv = report(y_val, p_val, 'LGB val')
    rt = report(y_te,  p_te,  'LGB test')
    all_results += [{'model':'LGB','split':'val',**rv},
                    {'model':'LGB','split':'test',**rt}]
    models_dict['LGB'] = {'model':lgb_m,'val_auc':rv['auc'],
                          'pred_val':p_val,'pred_te':p_te}

    imp = pd.DataFrame({'feature':lgb_m.feature_name(),
                        'importance':lgb_m.feature_importance('gain')
                        }).sort_values('importance',ascending=False)
    print("\nFeature importance:")
    print(imp.to_string(index=False))

# Calibration analysis
print("\n=== Calibration (LGB) by gap bucket ===")
if 'LGB' in models_dict:
    val_df = val.copy()
    val_df['pred'] = models_dict['LGB']['pred_val']
    val_df['gap_bucket'] = pd.cut(val_df['GapToAhead'],
        bins=[0,0.5,1,1.5,2,3], labels=['<0.5','0.5-1','1-1.5','1.5-2','2-3'])
    print(val_df.groupby('gap_bucket').agg(
        mean_pred=('pred','mean'),
        actual_rate=('OvertakeOccurred','mean'),
        n=('OvertakeOccurred','count')).round(3).to_string())

# Save best model
eval_df = pd.DataFrame(all_results)
print("\n=== Summary (AUC) ===")
print(eval_df.pivot(index='model',columns='split',values='auc').round(4).to_string())

best_name = max({k:v for k,v in models_dict.items()},
                key=lambda k: models_dict[k]['val_auc'])
print(f"\nBest: {best_name}")

# ── Isotonic calibration on the best model ────────────────────────────────────
# The raw LGB probabilities are systematically overconfident (3-4x actual rate).
# Fit isotonic regression on val predictions to correct this.
from sklearn.isotonic import IsotonicRegression
best_p_val = models_dict[best_name]['pred_val']
best_p_te  = models_dict[best_name]['pred_te']
iso = IsotonicRegression(out_of_bounds='clip')
iso.fit(best_p_val, y_val)
cal_p_val = iso.predict(best_p_val)
cal_p_te  = iso.predict(best_p_te)

print("\n=== Calibration check (after isotonic) ===")
cal_df = pd.DataFrame({'pred': cal_p_val, 'actual': y_val,
                       'gap': X_val['GapToAhead'].values})
cal_df['gap_bucket'] = pd.cut(cal_df['gap'],
    bins=[0, 0.5, 1, 1.5, 2, 3], labels=['<0.5','0.5-1','1-1.5','1.5-2','2-3'])
calib2 = cal_df.groupby('gap_bucket', observed=True).agg(
    mean_pred=('pred','mean'), actual_rate=('actual','mean'), n=('actual','count'))
print(calib2.to_string())

bundle = {
    'best_model_name': best_name,
    'models': models_dict,
    'features': FEATURES,
    'calibrator': iso,   # isotonic calibrator — apply after predict_proba
}
with open(os.path.join(MODELS_DIR,'overtake_model.pkl'),'wb') as f:
    pickle.dump(bundle, f)

eval_df.to_csv(os.path.join(MODELS_DIR,'overtake_model_eval.csv'),index=False)
print(f"Saved: {os.path.join(MODELS_DIR,'overtake_model.pkl')}")
