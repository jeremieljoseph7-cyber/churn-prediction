import json
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn risk predictor", layout="centered")


@st.cache_resource
def load_model():
    model = joblib.load("churn_model.joblib")
    with open("model_meta.json") as f:
        meta = json.load(f)
    return model, meta


model, meta = load_model()
THRESHOLD = meta["threshold"]

st.title("Customer churn risk predictor")
st.write("Enter a customer's details to estimate how likely they are to leave.")

# ---------- 1. Inputs ----------
col1, col2 = st.columns(2)

with col1:
    contract = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"])
    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly = st.slider("Monthly charge", 18.0, 119.0, 70.0)
    age = st.slider("Age", 19, 80, 40)
    referrals = st.slider("Number of referrals", 0, 11, 0)
    dependents = st.slider("Number of dependents", 0, 9, 0)

with col2:
    payment = st.selectbox(
        "Payment method", ["Bank Withdrawal", "Credit Card", "Mailed Check"]
    )
    internet = st.selectbox(
        "Internet type", ["Fiber Optic", "Cable", "DSL", "No Internet"]
    )
    married = st.selectbox("Married", ["No", "Yes"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    offer = st.selectbox(
        "Offer",
        ["No Offer", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"],
    )

with st.expander("More services (optional)"):
    security = st.checkbox("Online security")
    backup = st.checkbox("Online backup")
    protection = st.checkbox("Device protection plan")
    support = st.checkbox("Premium tech support")
    tv = st.checkbox("Streaming TV")
    movies = st.checkbox("Streaming movies")
    music = st.checkbox("Streaming music")

# ---------- 2. Build the row the model expects ----------
yes_no = lambda flag: "Yes" if flag else "No"
has_internet = internet != "No Internet"
avg_long_distance = 22.89  # typical value (dataset median)

row = {
    "Gender": "Male",
    "Age": age,
    "Under 30": yes_no(age < 30),
    "Senior Citizen": yes_no(age >= 65),
    "Married": married,
    "Dependents": yes_no(dependents > 0),
    "Number of Dependents": dependents,
    "Population": 17554,
    "Referred a Friend": yes_no(referrals > 0),
    "Number of Referrals": referrals,
    "Tenure in Months": tenure,
    "Offer": offer,
    "Phone Service": "Yes",
    "Avg Monthly Long Distance Charges": avg_long_distance,
    "Multiple Lines": "No",
    "Internet Service": yes_no(has_internet),
    "Internet Type": internet,
    "Avg Monthly GB Download": 17 if has_internet else 0,
    "Online Security": yes_no(security and has_internet),
    "Online Backup": yes_no(backup and has_internet),
    "Device Protection Plan": yes_no(protection and has_internet),
    "Premium Tech Support": yes_no(support and has_internet),
    "Streaming TV": yes_no(tv and has_internet),
    "Streaming Movies": yes_no(movies and has_internet),
    "Streaming Music": yes_no(music and has_internet),
    "Unlimited Data": "Yes",
    "Contract": contract,
    "Paperless Billing": paperless,
    "Payment Method": payment,
    "Monthly Charge": monthly,
    "Total Charges": monthly * tenure,
    "Total Refunds": 0.0,
    "Total Extra Data Charges": 0,
    "Total Long Distance Charges": avg_long_distance * tenure,
    "Total Revenue": monthly * tenure + avg_long_distance * tenure,
}

X_new = pd.DataFrame([row])[meta["columns"]]

# ---------- 3. Predict ----------
if st.button("Predict churn risk", type="primary"):
    prob = float(model.predict_proba(X_new)[0, 1])

    st.metric("Churn probability", f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= 0.60:
        st.error("High risk: prioritise a retention offer for this customer.")
    elif prob >= THRESHOLD:
        st.warning("Medium risk: the customer is flagged for follow-up.")
    else:
        st.success("Low risk: no action needed right now.")

    st.caption(
        f"Customers are flagged as at risk from a probability of {THRESHOLD:.0%}. "
        "This threshold was chosen to balance missed churners against "
        "unnecessary retention offers."
    )

# ---------- 4. Key drivers ----------
st.divider()
st.subheader("What drives churn overall")
if os.path.exists("importance.png"):
    st.image("importance.png", caption="Permutation importance on the test set")
else:
    st.info("Add importance.png next to app.py to show the feature importance chart.")

st.markdown(
    "- Month-to-month contracts are the biggest risk factor.\n"
    "- Customers with few or no referrals churn more.\n"
    "- New customers and customers over 60 churn more.\n"
    "- Customers with dependents are much more stable."
)
