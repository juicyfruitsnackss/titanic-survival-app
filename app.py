from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "train.csv"
MODEL_PATH = ROOT / "models" / "titanic.joblib"

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢", layout="wide")
st.title("Titanic Survival App 🚢")
st.write("Explore the Titanic dataset and predict whether a passenger survived.")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not DATA_PATH.exists():
    st.error("Could not find train.csv. Download the Titanic training data from Kaggle and place train.csv in this folder.")
    st.markdown("[Open the Kaggle Titanic data page](https://www.kaggle.com/competitions/titanic/data)")
    st.stop()

df = load_data()

c1, c2, c3 = st.columns(3)
c1.metric("Passengers", f"{len(df):,}")
c2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")

st.subheader("Explore the data")
tab1, tab2 = st.tabs(["Survival by sex", "Survival by passenger class"])

with tab1:
    chart_data = df.groupby(["Sex", "Survived"]).size().reset_index(name="Passengers")
    chart_data["Outcome"] = chart_data["Survived"].map({0: "Did not survive", 1: "Survived"})
    fig = px.bar(chart_data, x="Sex", y="Passengers", color="Outcome",
                 barmode="group", title="Survival counts by sex")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**WHY:** Compare survival outcomes by sex.\n\n"
                "**WHAT:** The chart shows passenger counts for each outcome.\n\n"
                "**SO WHAT:** The difference helps us explore patterns in the dataset; it does not prove that sex alone caused an outcome.")

with tab2:
    chart_data = df.groupby(["Pclass", "Survived"]).size().reset_index(name="Passengers")
    chart_data["Outcome"] = chart_data["Survived"].map({0: "Did not survive", 1: "Survived"})
    fig = px.bar(chart_data, x="Pclass", y="Passengers", color="Outcome",
                 barmode="group", title="Survival counts by passenger class",
                 labels={"Pclass": "Passenger class"})
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**WHY:** Compare outcomes across passenger classes.\n\n"
                "**WHAT:** The chart shows survival counts in classes 1, 2, and 3.\n\n"
                "**SO WHAT:** Passenger class may be associated with different survival outcomes.")

st.divider()
st.subheader("Predict passenger survival")

if not MODEL_PATH.exists():
    st.warning("The trained model has not been created yet. Run `python train_model.py` in the VS Code terminal, then refresh this page.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

with st.form("prediction_form"):
    left, right = st.columns(2)
    pclass = left.selectbox("Passenger class", [1, 2, 3])
    sex = right.selectbox("Sex", ["female", "male"])
    age = left.number_input("Age (years)", min_value=0.0, max_value=100.0, value=None, placeholder="Enter age")
    sibsp = right.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0)
    parch = left.number_input("Parents / children aboard", min_value=0, max_value=10, value=0)
    fare = right.number_input("Ticket fare", min_value=0.0, value=32.0)
    embarked = left.selectbox("Port of embarkation", ["S", "C", "Q"],
                              format_func=lambda x: {"S": "S - Southampton", "C": "C - Cherbourg", "Q": "Q - Queenstown"}[x])
    submitted = st.form_submit_button("Predict survival")

if submitted:
    if age is None:
        st.error("Please enter the passenger's age.")
    else:
        passenger = pd.DataFrame([{
            "Pclass": pclass, "Sex": sex, "Age": age,
            "SibSp": sibsp, "Parch": parch, "Fare": fare,
            "Embarked": embarked
        }])
        passenger = pd.get_dummies(passenger, columns=["Sex", "Embarked"], dtype=int)
        passenger = passenger.reindex(columns=model.feature_names_in_, fill_value=0)
        prediction = int(model.predict(passenger)[0])
        probability = float(model.predict_proba(passenger)[0][1])
        if prediction == 1:
            st.success("Prediction: Survived")
        else:
            st.error("Prediction: Did not survive")
        st.write(f"Estimated survival probability: **{probability:.1%}**")
        st.caption("This is a machine-learning estimate based on historical data, not a guarantee.")
