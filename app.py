import streamlit as st
import pickle
import pandas as pd
import numpy as np
from streamlit_folium import st_folium
import folium


# =========================
# LOAD MODELS
# =========================
model_crime = pickle.load(open("D:\Coding Stuff\pps3\model_crime.pkl", "rb"))
model_risk = pickle.load(open("D:\Coding Stuff\pps3\model_risk.pkl", "rb"))
scaler = pickle.load(open("D:\Coding Stuff\pps3\scaler.pkl", "rb"))
le = pickle.load(open("D:\Coding Stuff\pps3\label_encoder.pkl", "rb"))

# =========================
# CRIME CODE MAPPING
# =========================
crime_map = {
    110: "Criminal Homicide",
    121: "Rape, Forcible",
    210: "Robbery",
    220: "Attempted Robbery",
    230: "Assault with Deadly Weapon",
    231: "Assault on Police Officer",
    236: "Intimate Partner Assault",
    237: "Child Neglect",
    251: "Shots Fired",
    310: "Burglary",
    320: "Burglary Attempted",
    330: "Burglary from Vehicle",
    331: "Theft from Vehicle",
    341: "Grand Theft",
    343: "Shoplifting",
    350: "Theft Person",
    352: "Pickpocket",
    354: "Identity Theft",
    420: "Theft from Vehicle (Petty)",
    437: "Resisting Arrest",
    440: "Theft Plain",
    442: "Shoplifting (Petty)",
    480: "Vehicle Stolen",
    510: "Vehicle Theft",
    520: "Vehicle Attempt Theft",
    522: "Vehicle Theft (Other)",
    623: "Battery",
    624: "Battery - Simple Assault",
    625: "Other Assault",
    626: "Intimate Partner Assault",
    627: "Child Abuse",
    648: "Arson",
    649: "Document Forgery",
    662: "Fraud / Bunco",
    664: "Petty Theft",
    668: "Embezzlement",
    740: "Vandalism (Felony)",
    745: "Vandalism (Misdemeanor)",
    753: "Discharge Firearms",
    761: "Brandish Weapon",
    810: "Sexual Misconduct",
    812: "Crime Against Child",
    813: "Child Annoying",
    815: "Sexual Penetration",
    850: "Indecent Exposure",
    860: "Sexual Battery",
    886: "Disturbing Peace",
    888: "Trespassing",
    890: "Failure to Yield",
    900: "Violation of Court Order",
    901: "Restraining Order Violation",
    903: "Contempt of Court",
    930: "Criminal Threats",
    940: "Extortion",
    946: "Other Misc Crime",
    956: "Lewd Calls",
    999: "Others / Unknown"
}

# =========================
# FEATURE ENGINEERING
# =========================
def create_features(lat, lon, date, time):
    dt = pd.to_datetime(f"{date} {time}")
    
    hour = dt.hour
    month = dt.month
    dow = dt.dayofweek
    
    data = {
        "LAT": lat,
        "LON": lon,
        "Hour": hour,
        "Month": month,
        "DayOfWeek": dow,
        "hour_sin": np.sin(2*np.pi*hour/24),
        "hour_cos": np.cos(2*np.pi*hour/24),
        "month_sin": np.sin(2*np.pi*month/12),
        "month_cos": np.cos(2*np.pi*month/12),
        "dow_sin": np.sin(2*np.pi*dow/7),
        "dow_cos": np.cos(2*np.pi*dow/7),
    }
    
    return pd.DataFrame([data])

# =========================
# UI
# =========================
st.set_page_config(page_title="Crime Prediction LA", layout="wide")
st.title("🚔 Crime Prediction System (Los Angeles)")

# -------------------------
# DATE & TIME INPUT
# -------------------------
col1, col2 = st.columns(2)

with col1:
    date = st.date_input("📅 Select Date")

with col2:
    time = st.time_input("⏰ Select Time")

# -------------------------
# MAP
# -------------------------
st.subheader("📍 Click on Map to Select Location")

m = folium.Map(location=[34.05, -118.25], zoom_start=10)
m.add_child(folium.LatLngPopup())

map_data = st_folium(m, width=900, height=500)

lat, lon = None, None

if map_data and map_data.get("last_clicked"):
    lat = map_data["last_clicked"]["lat"]
    lon = map_data["last_clicked"]["lng"]
    st.success(f"Selected Location: LAT={lat:.5f}, LON={lon:.5f}")

# -------------------------
# PREDICTION
# -------------------------
if st.button("🔍 Predict Crime"):

    if lat is None or lon is None:
        st.error("❌ Please click on the map to select a location.")
    
    else:
        df = create_features(lat, lon, date, time)

        # Scale
        X_scaled = scaler.transform(df)

        # -------------------------
        # PREDICTIONS
        # -------------------------
        # Crime prediction (encoded → original)
        encoded_pred = model_crime.predict(X_scaled)[0]
        crm_cd = int(le.inverse_transform([encoded_pred])[0])

        # Risk prediction
        risk = float(model_risk.predict(X_scaled)[0])

        # Map to name
        crime_name = crime_map.get(crm_cd, "Unknown Crime")

        # -------------------------
        # OUTPUT
        # -------------------------
        st.subheader("📊 Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Crime Code", crm_cd)
            st.write(f"🧾 **Crime Type:** {crime_name}")

        with col2:
            st.metric("Risk Percentage", f"{risk:.2f}%")

        # Risk level
        if risk > 70:
            st.error("🔴 High Risk Area")
        elif risk > 40:
            st.warning("🟡 Medium Risk Area")
        else:
            st.success("🟢 Low Risk Area")