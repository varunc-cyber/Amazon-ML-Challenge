"""LightGBM pair classifier (MIT license). Fixed seeds for reproducibility."""
import lightgbm as lgb
import numpy as np

SEED = 42
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              seed=SEED, deterministic=True, force_row_wise=True, verbose=-1, num_threads=0)


# Stage-1 models only feed stage 2, and must score ~10^8 pairs: fewer, larger steps.
PARAMS_FAST = dict(PARAMS, learning_rate=0.1)


def train(X, y, X_es, y_es, feature_names, rounds=2000, params=PARAMS):
    """Early stopping uses a held-out slice of TRAIN entities (never the validation set)."""
    dtr = lgb.Dataset(X, y, feature_name=feature_names, free_raw_data=True)
    des = lgb.Dataset(X_es, y_es, reference=dtr)
    return lgb.train(params, dtr, rounds, valid_sets=[des],
                     callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])


def train_rows(X, y, r_tr, r_es, feature_names, rounds=2000, params=PARAMS):
    """Like train(), but gathers the rows itself and builds LightGBM's binned Dataset
    before dropping the raw float copy (halves peak memory on ~1e7-row matrices)."""
    dtr = lgb.Dataset(np.asarray(X[r_tr]), y[r_tr], feature_name=feature_names, free_raw_data=True)
    dtr.construct()
    des = lgb.Dataset(np.asarray(X[r_es]), y[r_es], reference=dtr).construct()
    return lgb.train(params, dtr, rounds, valid_sets=[des],
                     callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])


def predict(booster, X):
    return booster.predict(X, num_iteration=booster.best_iteration).astype(np.float32)
