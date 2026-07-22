#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import joblib


# In[2]:


from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# In[3]:


df=pd.read_csv("datasets/data_for_fleet_dna_composite_data.csv")


# In[4]:


df.head()


# In[5]:


df.info()


# In[6]:


df.shape


# In[7]:


df.describe()


# In[8]:


print(df.columns.tolist())


# In[9]:


selected_cols = [
    "distance_total",
    "driving_time_seconds",
    "trip_count",
    "total_average_speed",
    "driving_average_speed",
    "total_stops",
    "average_stop_duration",
    "percent_zero",
    "total_elevation_gained",
    "mean_road_grade"
]

df[selected_cols].describe().T


# In[10]:


selected_cols = [
    "class_id",
    "voc_id",
    "type_id",
    "drive_id",
    "fuel_id",
    "trip_count",
    "distance_total",
    "driving_time_seconds",
    "total_average_speed",
    "driving_average_speed",
    "total_stops",
    "average_stop_duration",
    "percent_zero",
    "total_elevation_gained",
    "total_elevation_lost",
    "mean_road_grade",
    "max_road_grade",
    "acceleration_events_per_mile",
    "deceleration_events_per_mile",
    "average_acceleration_ft_per_second_squared",
    "average_deceleration_ft_per_second_squared"
]

fleet_df = df[selected_cols].copy()

fleet_df.head()


# In[11]:


fleet_df.shape


# In[12]:


fleet_df.isnull().sum()


# In[13]:


fleet_df.describe().T


# In[14]:


fleet_df[fleet_df["average_stop_duration"] < 0].shape


# In[15]:


fleet_df[fleet_df["average_stop_duration"] < 0][["average_stop_duration"]].head(20)


# In[16]:


fleet_df = fleet_df[fleet_df["average_stop_duration"] >= 0]
fleet_df.shape


# In[17]:


(fleet_df["average_stop_duration"] < 0).sum()


# In[18]:


selected_cols = [

# Vehicle Information
"class_id",
"voc_id",
"type_id",
"drive_id",
"fuel_id",

# Route
"trip_count",
"distance_total",
"driving_time_seconds",

# Driving
"driving_average_speed",
"total_average_speed",

# Stops
"total_stops",
"average_stop_duration",
"percent_zero",

# Terrain
"total_elevation_gained",
"max_road_grade",

# Behaviour
"acceleration_events_per_mile",
"deceleration_events_per_mile",
"average_acceleration_ft_per_second_squared"
]
fleet_df = df[selected_cols].copy()

fleet_df.head()


# In[19]:


fleet_df.dtypes


# In[20]:


fleet_df.duplicated().sum()


# In[21]:


fleet_df.to_csv("datasets/fleet_useful.csv", index=False)


# Stage 1 : RULE ENGINE

# In[22]:


def _range_score(distance):
    if distance <= 36:
        return 100
    elif distance <= 57:
        return 90
    elif distance <= 85:
        return 75
    elif distance <= 150:
        return 55
    elif distance <= 250:
        return 35
    else:
        return 15
 
 
def _idle_score(idle):
    if idle >= 58:
        return 100
    elif idle >= 44:
        return 85
    elif idle >= 29:
        return 65
    elif idle >= 15:
        return 40
    else:
        return 20
 
 
def _stop_duration_score(duration):
    if duration >= 747:
        return 100
    elif duration >= 354:
        return 85
    elif duration >= 166:
        return 65
    elif duration >= 60:
        return 40
    else:
        return 20
 
 
def _stop_frequency_score(stops):
    if stops >= 135:
        return 100
    elif stops >= 80:
        return 85
    elif stops >= 41:
        return 65
    elif stops >= 15:
        return 40
    else:
        return 20
 
 
def _speed_score(speed):
    if speed <= 20:
        return 100
    elif speed <= 24:
        return 90
    elif speed <= 32:
        return 75
    elif speed <= 40:
        return 55
    else:
        return 35
 
 
def _grade_score(grade):
    if grade <= 0.078:
        return 100
    elif grade <= 0.116:
        return 85
    elif grade <= 0.167:
        return 65
    elif grade <= 0.25:
        return 40
    else:
        return 20
 
 
def _acceleration_score(acc):
    if acc <= 0.91:
        return 100
    elif acc <= 1.20:
        return 85
    elif acc <= 1.45:
        return 65
    elif acc <= 1.80:
        return 40
    else:
        return 20
 
 
# Domain-knowledge category lookup tables
CLASS_SCORE = {2: 100, 3: 95, 4: 90, 5: 80, 6: 70, 7: 60, 8: 45}
 
TYPE_SCORE = {
    5: 75,   # City Transit Bus
    25: 50,  # Refuse Truck
    26: 85,  # School Bus
    28: 95,  # Service Van
    31: 98,  # Step Van
    32: 80,  # Straight Truck
    36: 40,  # Tractor
    39: 98,  # Walk-In Van
}
 
VOC_SCORE = {
    1: 95,   # Telecom
    2: 98,   # Beverage Delivery
    3: 97,   # Warehouse Delivery
    4: 99,   # Parcel Delivery
    5: 85,   # School Bus
    6: 95,   # Linen Delivery
    7: 55,   # Refuse Pickup
    10: 75,  # Mass Transit
    14: 98,  # Food Delivery
    16: 90,  # Utility
    18: 99,  # Local Delivery
}
 
FUEL_SCORE = {0: 95, 1: 90, 2: 100, 3: 80}       # Gasoline, Diesel, Already Electric, CNG
DRIVE_SCORE = {0: 90, 1: 95, 2: 85, 3: 92}        # Conventional, Parallel Hybrid, Hydraulic Hybrid, Series Hybrid

DEFAULT_CATEGORY_SCORE = 60


# In[23]:


print(fleet_df["class_id"].unique())


# In[24]:


print(fleet_df["voc_id"].unique())


# In[25]:


print(fleet_df["type_id"].unique())


# In[ ]:





# In[26]:


def compute_rule_based_readiness(vehicle: dict) -> dict:
    
    range_score = _range_score(vehicle["distance_total"])
 
    idle_score = _idle_score(vehicle["percent_zero"])
    stop_duration_score = _stop_duration_score(vehicle["average_stop_duration"])
    stop_frequency_score = _stop_frequency_score(vehicle["total_stops"])
    charging_score = (
        0.40 * idle_score + 0.35 * stop_duration_score + 0.25 * stop_frequency_score
    )
 
    speed_score = _speed_score(vehicle["driving_average_speed"])
    grade_score = _grade_score(vehicle["max_road_grade"])
    acceleration_score = _acceleration_score(vehicle["average_acceleration_ft_per_second_squared"])
    operation_score = (
        0.40 * speed_score + 0.35 * grade_score + 0.25 * acceleration_score
    )
 
    class_score = CLASS_SCORE.get(vehicle["class_id"], DEFAULT_CATEGORY_SCORE)
    type_score = TYPE_SCORE.get(vehicle["type_id"], DEFAULT_CATEGORY_SCORE)
    voc_score = VOC_SCORE.get(vehicle["voc_id"], DEFAULT_CATEGORY_SCORE)
    fuel_score = FUEL_SCORE.get(vehicle["fuel_id"], DEFAULT_CATEGORY_SCORE)
    drive_score = DRIVE_SCORE.get(vehicle["drive_id"], DEFAULT_CATEGORY_SCORE)
    vehicle_score = (
        0.25 * class_score + 0.30 * type_score + 0.25 * voc_score +
        0.10 * drive_score + 0.10 * fuel_score
    )
 
    fleet_readiness_score = (
        0.30 * range_score + 0.30 * charging_score +
        0.25 * operation_score + 0.15 * vehicle_score
    )
 
    # ---- Decision revision engine (domain overrides) ----
    score = fleet_readiness_score
 
    if vehicle["class_id"] >= 7 and vehicle["distance_total"] > 180:
        score -= 12  # heavy vehicle + long distance
    if vehicle["class_id"] >= 7 and vehicle["total_stops"] < 40:
        score -= 10  # heavy vehicle + few charging opportunities
    if vehicle["class_id"] >= 7 and vehicle["percent_zero"] < 25:
        score -= 8   # heavy vehicle + low idle time
    if vehicle["voc_id"] == 8:
        score -= 15  # long-haul trucks are difficult to electrify
    if vehicle["type_id"] == 36:
        score -= 12  # tractor applications
 
    score = max(0, min(score, 100))
 
    return {
        "range_score": range_score,
        "charging_score": round(charging_score, 2),
        "operation_score": round(operation_score, 2),
        "vehicle_score": round(vehicle_score, 2),
        "fleet_readiness_score": round(score, 2),
    }
 


# Stage 2 : ML SURROGATE

# In[27]:


RAW_DATA_PATH = "datasets/fleet_useful.csv"
MODEL_OUT_PATH = "fleet_readiness_model.pkl"
FEATURE_COLS_OUT_PATH = "feature_columns.pkl"


# In[28]:


FEATURE_COLUMNS = [
    "class_id", "voc_id", "type_id", "drive_id", "fuel_id",
    "trip_count", "distance_total", "driving_time_seconds",
    "driving_average_speed", "total_average_speed",
    "total_stops", "average_stop_duration", "percent_zero",
    "total_elevation_gained", "max_road_grade",
    "acceleration_events_per_mile", "deceleration_events_per_mile",
    "average_acceleration_ft_per_second_squared",
]


# In[29]:


def clean_fleet_data(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning step as your notebook: drop rows with impossible
    negative stop durations (sensor/logging errors)."""
    df = df[df["average_stop_duration"] >= 0].copy()
    return df
 
 
def train_model():
    print("Loading raw fleet data...")
    df = pd.read_csv(RAW_DATA_PATH)
    df = clean_fleet_data(df)
    print(f"After cleaning: {df.shape[0]} rows")
 
    # Build the training label using Stage A's rule engine, row by row
    print("Generating rule-based readiness labels...")
    labels = df.apply(
        lambda row: compute_rule_based_readiness(row)["fleet_readiness_score"],
        axis=1,
    )
    df["fleet_readiness_score"] = labels
 
    X = df[FEATURE_COLUMNS]
    y = df["fleet_readiness_score"]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
 
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 10, 12],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }
 
    rf = RandomForestRegressor(random_state=42)
    grid = GridSearchCV(
        estimator=rf, param_grid=param_grid, cv=5,
        scoring="r2", n_jobs=-1, verbose=1,
    )
    grid.fit(X_train, y_train)
 
    print("Best Parameters:", grid.best_params_)
    print("Best CV Score:", grid.best_score_)
 
    best_rf = grid.best_estimator_
    y_pred = best_rf.predict(X_test)
 
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)
    print(f"\nMAE  : {round(mae, 3)}")
    print(f"RMSE : {round(rmse, 3)}")
    print(f"R^2  : {round(r2, 4)}  "
          f"(expected to be very high — model is learning a deterministic "
          f"formula of its own inputs, not an unknown outcome)")
 
    joblib.dump(best_rf, MODEL_OUT_PATH)
    joblib.dump(FEATURE_COLUMNS, FEATURE_COLS_OUT_PATH)
    print(f"\nSaved model -> {MODEL_OUT_PATH}")
    print(f"Saved feature columns -> {FEATURE_COLS_OUT_PATH}")
 
    return best_rf
 


# In[30]:


# ml surrogate- backend interference
def predict_readiness(vehicle: dict, model=None) -> float:
    """
    THE function your backend calls per user request.
 
    vehicle : dict — the raw fleet input from the frontend form, must
              contain all FEATURE_COLUMNS keys.
    Returns : a single float readiness score (0-100).
    """
    if model is None:
        model = joblib.load(MODEL_OUT_PATH)
        feature_cols = joblib.load(FEATURE_COLS_OUT_PATH)
    else:
        feature_cols = FEATURE_COLUMNS
 
    row = pd.DataFrame([{col: vehicle[col] for col in feature_cols}])
    predicted_score = model.predict(row)[0]
    return round(float(predicted_score), 2)
 


# In[33]:


trained_model = train_model()


# In[34]:


if __name__ == "__main__":
    
 
    print("\n" + "=" * 60)
    print("EXAMPLE INFERENCE — comparing rule engine vs ML surrogate")
    print("=" * 60)
 
    example_vehicle = {
        "class_id": 7, "voc_id": 10, "type_id": 5, "drive_id": 0, "fuel_id": 1,
        "trip_count": 4, "distance_total": 172.913326, "driving_time_seconds": 284,
        "driving_average_speed": 21.88, "total_average_speed": 9.38,
        "total_stops": 317, "average_stop_duration": 121.34, "percent_zero": 57.13,
        "total_elevation_gained": 11801.59, "max_road_grade": 0.18,
        "acceleration_events_per_mile": 6.78, "deceleration_events_per_mile": 6.78,
        "average_acceleration_ft_per_second_squared": 1.61,
    }
 
    rule_result = compute_rule_based_readiness(example_vehicle)
    ml_score = predict_readiness(example_vehicle, model=trained_model)
 
    print("\nRule-engine breakdown:")
    for k, v in rule_result.items():
        print(f"  {k}: {v}")
 
    print(f"\nML surrogate prediction : {ml_score}")
    print(f"Rule engine final score : {rule_result['fleet_readiness_score']}")
    print("(These should be very close — that's the point: the ML model")
    print(" learned to reproduce the rule engine as one fast function call)")
 


# In[ ]:




