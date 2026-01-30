from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_models(X, y):
    rf = RandomForestClassifier()
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    rf.fit(X, y)
    xgb.fit(X, y)
    return rf, xgb
