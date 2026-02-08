import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Abhay Salary Predictor",
    page_icon="💼",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("salary.joblib")

model = load_model()

st.markdown("<h1 style='text-align:center;'>💰 Salary Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict salary & visualize growth with experience</p>", unsafe_allow_html=True)
st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("👤 Age (years)", min_value=18, max_value=65, step=1)

with col2:
    experience = st.number_input("🧠 Experience (years)", min_value=0, max_value=45, step=1)

if st.button("🔮 Predict Salary", use_container_width=True):

    input_data = np.array([[age, experience]])
    salary = model.predict(input_data)[0]

    st.success(f"💸 Estimated Monthly Salary: ₹ {salary:,.0f}")
    st.balloons()

    st.subheader("📈 Salary Growth with Experience")

    exp_range = np.arange(0, experience + 6)
    age_range = np.full_like(exp_range, age)

    graph_input = np.column_stack((age_range, exp_range))
    salaries = model.predict(graph_input)

    fig, ax = plt.subplots()
    ax.plot(exp_range, salaries)
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Predicted Salary (₹)")
    ax.set_title("Salary Growth Trend")

    st.pyplot(fig)

st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:gray;'>Built with ❤️ using Streamlit & Machine Learning by ABHAY</p>",
    unsafe_allow_html=True
)
