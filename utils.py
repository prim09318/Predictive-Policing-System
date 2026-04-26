import numpy as np
import pandas as pd

def create_features(lat, lon, date, time):
    dt = pd.to_datetime(f"{date} {time}")
    
    
    hour = dt.hour
    month = dt.month
    dow = dt.dayofweek
    
    features = {
        "LAT": lat,
        "LON": lon,
        "Hour": hour,
        "Month": month,
        "DayOfWeek": dow,
        
        # cyclic features
        "hour_sin": np.sin(2*np.pi*hour/24),
        "hour_cos": np.cos(2*np.pi*hour/24),
        "month_sin": np.sin(2*np.pi*month/12),
        "month_cos": np.cos(2*np.pi*month/12),
        "dow_sin": np.sin(2*np.pi*dow/7),
        "dow_cos": np.cos(2*np.pi*dow/7),
    }
    
    return pd.DataFrame([features])