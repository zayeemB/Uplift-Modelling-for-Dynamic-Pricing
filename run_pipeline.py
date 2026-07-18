from src.data_ingest import load_data
from src.preprocess import process
from src.model import train_model

from sklearn.model_selection import train_test_split 
from sklearn.metrics import roc_auc_score
from sklift.metrics import qini_auc_score, qini_curve
from sklift.viz import plot_qini_curve

import matplotlib.pyplot as plt
import joblib
    


df = load_data()
X, y, t = process(df)

X_train, X_test, y_train, y_test, t_train, t_test = \
    train_test_split(X, y, t, test_size=0.15, train_size=0.85, random_state=42)

baseline_mask = (t_train == 0)

X_baseline = X_train[baseline_mask]
X_treatment = X_train[~baseline_mask]

y_baseline = y_train[baseline_mask]
y_treatment = y_train[~baseline_mask]

baseline_test_mask = (t_test == 0)

print("Training baseline model...")

model_0 = train_model(X_baseline, y_baseline)
y_baseline_prob = model_0.predict_proba(X_test[baseline_test_mask])

print(f"Baseline achieved an roc-auc score of \
      {roc_auc_score(y_test[baseline_test_mask], y_baseline_prob[:,1])}", end="\n\n")

print("Training treatment model...")

model_1 = train_model(X_treatment, y_treatment)
y_treatment_prob = model_1.predict_proba(X_test[~baseline_test_mask])

print(f"Treatment achieved an roc-auc score of \
      {roc_auc_score(y_test[~baseline_test_mask], y_treatment_prob[:,1])}", end="\n\n")


y_0_prob = model_0.predict_proba(X_test)
y_1_prob = model_1.predict_proba(X_test)

cate_predictions =  y_1_prob[:,1] - y_0_prob[:,1]

print(qini_auc_score(y_test, cate_predictions, t_test))

auqc = qini_auc_score(
    y_true=y_test, 
    uplift=cate_predictions, 
    treatment=t_test
)

disp = plot_qini_curve(
    y_true=y_test, 
    uplift=cate_predictions, 
    treatment=t_test, 
    random=True, 
    perfect=True,
    name=f"Uplift Model (AUQC = {auqc:.3f})"
)

plt.legend(loc="lower right")

# Use tight_layout to ensure no labels or titles get cropped
plt.title("Uplift Model Evaluation: Qini Curve")
plt.tight_layout()
plt.savefig("./metrics/qini_curve_perfet.png")

joblib.dump(model_0, 'model_0.joblib')
joblib.dump(model_1, 'model_1.joblib')
