from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Uplift CATE API")

# Load models into memory ONCE when the server starts
try:
    model_0 = joblib.load('model_0.joblib')
    model_1 = joblib.load('model_1.joblib')
except Exception as e:
    raise RuntimeError(f"Could not load models: {e}")

# Define the expected incoming JSON payload structure
class CustomerData(BaseModel):
    recency: int
    history: float
    channel: str
    zip_code: str
    mens: bool
    womens: bool
    newbie: bool

EXPECTED_COLUMNS = [
    'recency', 
    'history', 
    'mens', 
    'womens', 
    'newbie', 
    'zip_code_Suburban', 
    'zip_code_Urban',
    'channel_Phone', 
    'channel_Web'
]

@app.post("/predict_uplift")
def predict_uplift(customer: CustomerData):
    try:
        df = pd.DataFrame([customer.model_dump()])
        
        df_encoded = pd.get_dummies(df)
        
        # Force the 1-row dataframe to match the training columns.
        # Any missing columns (e.g., channel_Web if they sent channel_Phone) 
        # are automatically filled with 0.
        df_encoded = df_encoded.reindex(columns=EXPECTED_COLUMNS, fill_value=0)
        
        # Convert to a float numpy array for scikit-learn
        X = df_encoded.astype(float).values

        # Calculate Probabilities
        prob_0 = model_0.predict_proba(X)[0][1] # Get prob of class 1 for control
        prob_1 = model_1.predict_proba(X)[0][1] # Get prob of class 1 for treatment
        
        # Calculate CATE
        cate = prob_1 - prob_0
        
        # Return the response
        return {
            "control_probability": round(prob_0, 4),
            "treatment_probability": round(prob_1, 4),
            "cate_score": round(cate, 4),
            "recommendation": "target" if cate > 0.05 else "do_not_target"
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    