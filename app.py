import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

model = joblib.load("models/best_house_price_model.pkl")
df = pd.read_csv("data/cleaned_train.csv")

st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
}
.sub-text {
    font-size: 18px;
    color: #d1d5db;
}
.result-box {
    background: linear-gradient(135deg, #2563eb, #1e40af);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
}
.card {
    background: #f9fafb;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e5e7eb;
    color: #111827;
    font-size: 16px;
    line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🏠 House Price Prediction App</div>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Predict estimated house prices using a machine learning regression model.</p>', unsafe_allow_html=True)

st.divider()

left, right = st.columns([1.2, 1])

with left:
    st.markdown("### Enter House Information")

    col1, col2 = st.columns(2)

    with col1:
        gr_liv_area = st.number_input("Living Area (sq ft)", 300, 6000, 1500)
        overall_qual = st.slider("Overall Quality", 1, 10, 7)
        year_built = st.number_input("Year Built", 1800, 2026, 2005)

    with col2:
        garage_cars = st.slider("Garage Capacity", 0, 5, 2)
        total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 4000, 800)
        full_bath = st.slider("Full Bathrooms", 0, 4, 2)

    predict_btn = st.button("Predict House Price", use_container_width=True)

with right:
    st.markdown("### Project Summary")
    st.markdown("""
    <div class="card">
        <b>Model Type:</b> Regression<br><br>
        <b>Dataset:</b> Kaggle House Prices<br><br>
        <b>Algorithms:</b> Linear Regression, Decision Tree, Random Forest<br><br>
        <b>Evaluation:</b> MAE, RMSE, R² Score<br><br>
        <b>Output:</b> Estimated house sale price
    </div>
    """, unsafe_allow_html=True)

if predict_btn:
    sample = df.drop("SalePrice", axis=1).iloc[0].copy()

    sample["GrLivArea"] = gr_liv_area
    sample["OverallQual"] = overall_qual
    sample["YearBuilt"] = year_built
    sample["GarageCars"] = garage_cars
    sample["TotalBsmtSF"] = total_bsmt_sf
    sample["FullBath"] = full_bath

    sample_df = pd.DataFrame([sample])
    prediction = model.predict(sample_df)[0]

    st.divider()

    st.markdown(f"""
    <div class="result-box">
        <h2>Estimated House Price</h2>
        <h1>${prediction:,.2f}</h1>
        <p>This prediction is generated using the trained machine learning model.</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

st.markdown("### How This Project Works")
st.write("""
This app takes important house features as input, sends them to the trained machine learning model,
and returns an estimated house sale price. The model was trained using cleaned housing data and evaluated
with regression metrics.
""")