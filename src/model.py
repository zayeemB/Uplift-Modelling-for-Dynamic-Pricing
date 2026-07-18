from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import RocCurveDisplay

import matplotlib.pyplot as plt

from pathlib import Path


def train_model(X_train, y_train, model_name='logistic'):
    """
    Trains a classification model on given data.

    Args:
        X: matrix of data points (features), each row corresponds to a
           list of features.
        y: corresponding labels
        model: {'logistic', 'svm', 'gbc} default is 'logistic'
    """ 
    
    valid_models = ['logistic', 'svm', 'gbc']

    if model_name not in valid_models:
        raise ValueError(f"Invalid model_name: '{model_name}'. Must be one of {valid_models}")
    

    if model_name == 'logistic':
        model = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)

    elif model_name == 'svm':
        base_svm = SVC(class_weight='balanced', random_state=42, kernel='rbf')
        # Wrap it in the Calibrator to force it to output probabilities
        model = CalibratedClassifierCV(base_svm, ensemble=False)

    elif model_name == 'gbc':
        model = HistGradientBoostingClassifier(class_weight='balanced', random_state=42)


    model.fit(X_train, y_train)
    return model

def evaluate_metrics(models, X_test, y_test, path="./metrics"):
    """
    Generates the roc curve and calculates the roc_auc of the model(s).

    Args:
        models: A single trained model, a list of models, or a dict of {name: model}
        X_test: The features of the test dataset
        y_test: The true labels of the test dataset
        path: Directory to save the output curves 
    """
   
    Path(path).mkdir(parents=True, exist_ok=True)
    
    if not isinstance(models, dict):
        # If it's a single model, wrap it in a list
        if not isinstance(models, (list, tuple)):
            models = [models]
        # Auto-generate names using the class name (e.g., 'LogisticRegression')
        models = {type(model).__name__: model for model in models}


    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)

    # Add a baseline "random guess" diagonal line
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess')

    ax.set_title("ROC Curves Comparison")
    plt.legend()
    
    save_file = Path(path) / "roc_curve_comparison.png"
    plt.savefig(save_file, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Graph successfully saved to: {save_file}")
