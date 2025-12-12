import streamlit as st

# Example: let's say predicted_price comes from your FastAPI call
predicted_price = 123456.78

st.title("🏠 House Price Prediction")

st.markdown("## Input features:")
st.write({
    "Bedrooms": 3,
    "Bathrooms": 2,
    "Square Feet": 1500
})

# Display prediction beautifully
st.metric(label="Predicted House Price", value=f"${predicted_price:,.2f}")

# Optional: colored info box
st.success(f"The model predicts the house price is ${predicted_price:,.2f}")
