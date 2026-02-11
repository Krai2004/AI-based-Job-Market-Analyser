import streamlit as st
import pandas as pd
import sys
import os
import ast
import numpy as np
import re


project_root = os.path.abspath(".")
if project_root not in sys.path:
    sys.path.append(project_root)

from src.predictor import predict_salary
from src.recommender import build_high_pay_skillset, recommend_skills


st.set_page_config(
    page_title="AI Job Market Intelligence",
    page_icon="💼",
    layout="centered"
)


@st.cache_data
def load_data():
    return pd.read_csv("data/jobs.csv")

data = load_data()


def convert_to_list(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

def clean_salary(s):
    if pd.isnull(s):
        return np.nan
    s = re.sub(r"[^\d\-]", "", str(s))
    if "-" in s:
        low, high = s.split("-")
        if low.isdigit() and high.isdigit():
            return (int(low) + int(high)) / 2
    if s.isdigit():
        return int(s)
    return np.nan

data["skills_list"] = data["skills"].apply(convert_to_list)
data["salary_clean"] = data["salary"].apply(clean_salary)

market_skills = build_high_pay_skillset(data)

st.title("💼 AI Job Market Intelligence")
st.caption("Predict salary & discover skills that increase market value")

st.divider()

st.subheader("👤 Your Profile")

user_skills = st.multiselect(
    "Your current skills",
    options=sorted(market_skills),
    help="Select all skills you already know"
)

seniority_options = sorted(data["seniority_level"].dropna().unique())
seniority = st.selectbox(
    "Seniority level",
    seniority_options
)

location_options = sorted(data["location"].dropna().unique())
location = st.selectbox(
    "Preferred job location",
    location_options
)

st.divider()

if st.button("🔍 Predict Salary & Get Recommendations", use_container_width=True):

    if not user_skills:
        st.warning("Please select at least one skill.")
    else:
        X_cols = pd.read_csv("models/training_columns.csv").columns

        salary = predict_salary(
            user_skills=user_skills,
            seniority=seniority,
            location=location,
            columns=X_cols
        )

        st.success(f"💰 Estimated Salary: ₹ {int(salary):,}")

        recs = recommend_skills(user_skills, market_skills)

        if recs:
            st.subheader("🚀 Skills to boost your salary")
            for r in recs:
                st.markdown(f"✅ **{r}**")
        else:
            st.info("🎉 Your skill set already aligns well with high-paying roles!")


st.divider()
st.caption("Built with ❤️ using Machine Learning & Market Data")
