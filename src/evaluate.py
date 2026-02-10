
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from .data import make_dataset
import joblib

def main():
    X,y = make_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    model = joblib.load('model.joblib')
    proba = model.predict_proba(Xte)[:,1]
    fpr, tpr, _ = roc_curve(yte, proba)
    roc_auc = auc(fpr, tpr)
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Calibration plot
    frac_pos, mean_pred = calibration_curve(yte, proba, n_bins=10)
    plt.figure()
    plt.plot(mean_pred, frac_pos, marker='o')
    plt.plot([0,1],[0,1],'--')
    plt.title('Calibration')
    plt.xlabel('Mean predicted')
    plt.ylabel('Fraction of positives')
    plt.savefig('calibration.png', bbox_inches='tight')

    # Permutation importance
    r = permutation_importance(model, Xte, yte, n_repeats=5, random_state=0, n_jobs=-1)
    imp = sorted(zip(X.columns, r.importances_mean), key=lambda x: x[1], reverse=True)
    with open('feature_importance.json','w') as f:
        json.dump(imp, f, indent=2)

if __name__ == '__main__':
    main()
