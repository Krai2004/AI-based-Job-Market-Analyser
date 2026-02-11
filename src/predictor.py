import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "salary_model.pkl"
model = joblib.load(MODEL_PATH)

def create_input_template(columns):
    return pd.DataFrame(0, index=[0], columns=columns)

def predict_salary(user_skills, seniority, location, columns):
    sample = create_input_template(columns)

    for skill in user_skills:
        if skill in sample.columns:
            sample.loc[0, skill] = 1

    s_col = f"seniority_level_{seniority}"
    if s_col in sample.columns:
        sample.loc[0, s_col] = 1

    l_col = f"location_{location}"
    if l_col in sample.columns:
        sample.loc[0, l_col] = 1

    prediction = model.predict(sample)[0]
    return float(prediction)
