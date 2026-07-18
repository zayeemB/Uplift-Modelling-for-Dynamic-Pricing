from src.data_ingest import load_data
from src.preprocess import process
from src.model import train_model, evaluate_metrics

from sklearn.model_selection import train_test_split 


df = load_data()
X, y, t = process(df)

X_train, X_test, y_train, y_test, t_train, t_test = \
    train_test_split(X, y, t, test_size=0.15, train_size=0.85)

print("Training models...")

model_A = train_model(X_train, y_train, 'logistic')
model_B = train_model(X_train, y_train, 'svm')
model_C = train_model(X_train, y_train, 'gbc')

print("Finished training models...")

my_models = {
    "Logistic (Balanced)": model_A,
    "RBF Kernel SVM": model_B,
    "Gradient Boosting": model_C
}

evaluate_metrics(my_models, X_test, y_test)