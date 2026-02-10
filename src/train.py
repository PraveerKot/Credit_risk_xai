
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from .data import make_dataset
import joblib

def main():
    X,y = make_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    pipe = Pipeline([('gb', GradientBoostingClassifier(random_state=0))])
    param = {'gb__n_estimators':[150,250], 'gb__max_depth':[2,3], 'gb__learning_rate':[0.05,0.1]}
    gs = GridSearchCV(pipe, param, scoring='roc_auc', cv=3, n_jobs=-1, verbose=0)
    gs.fit(Xtr, ytr)
    best = gs.best_estimator_
    cal = CalibratedClassifierCV(best, method='isotonic', cv=3)
    cal.fit(Xtr, ytr)
    proba = cal.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, proba)
    print(f"Test ROC-AUC: {auc:.4f}")
    joblib.dump(cal, 'model.joblib')
    joblib.dump(gs.best_params_, 'best_params.json')

if __name__ == '__main__':
    main()
