#!/usr/bin/env python
# coding: utf-8

# In[47]:


import pandas as pd

fleet_df = pd.read_csv("datasets/fleet_useful.csv")

ev_df = pd.read_csv("datasets/ev database.csv")


# In[48]:


print(fleet_df.shape)
print(ev_df.shape)


# In[49]:


ev_df.head()


# In[50]:


fleet_vehicle=fleet_df.iloc[0]
fleet_vehicle


# In[51]:


fleet_vehicle[
[
    "class_id",
    "type_id",
    "voc_id",
    "distance_total",
    "driving_average_speed",
    "total_stops",
    "average_stop_duration",
    "percent_zero"
]
]


# In[ ]:





# In[52]:


from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import json
 
FLEET_DATA_PATH = "fleet_useful.csv"   
OUTPUT_PATH = "learned_voc_similarity.json"
 
# Behavioral features that define a vocation's "operational profile"
PROFILE_FEATURES = [
    "distance_total",
    "driving_average_speed",
    "total_stops",
    "average_stop_duration",
    "percent_zero",
    "total_elevation_gained",
    "max_road_grade",
    "acceleration_events_per_mile",
]
 
TOP_N_SIMILAR = 3  # how many similar vocations to keep per voc_id (self + up to 2 others)
 
 
def build_voc_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Average operational profile per vocation, across all its real trips."""
    return df.groupby("voc_id")[PROFILE_FEATURES].mean()
 
 
def learn_voc_similarity(profiles: pd.DataFrame) -> dict:
    """
    Standardizes each feature (so distance_total's large scale doesn't
    dominate percent_zero's small scale), then computes cosine similarity
    between every pair of vocation profile vectors.
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(profiles.values)
 
    sim_matrix = cosine_similarity(scaled)
    voc_ids = profiles.index.tolist()
 
    similarity_map = {}
    for i, voc_id in enumerate(voc_ids):
        # rank all other vocations by similarity to this one, descending
        sims = [(voc_ids[j], sim_matrix[i][j]) for j in range(len(voc_ids)) if j != i]
        sims.sort(key=lambda x: x[1], reverse=True)
 
        top_similar = [voc_id] + [v for v, score in sims[: TOP_N_SIMILAR - 1]]
        similarity_map[int(voc_id)] = top_similar
 
    return similarity_map
 
 
def get_similar_voc_ids(voc_id: int, similarity_map: dict) -> list:
    """Same signature as the hand-crafted version — drop-in replacement."""
    return similarity_map.get(voc_id, [voc_id])
 


# In[53]:


import json

with open("learned_voc_similarity.json") as f:   # adjust path if it's in datasets/
    VOC_SIMILARITY = {int(k): v for k, v in json.load(f).items()}

print(VOC_SIMILARITY)   # <- add this line so you can SEE it worked, not just assume


# In[54]:


'''
if __name__ == "__main__":
    print("Loading fleet data...")
    df =pd.read_csv("datasets/fleet_useful.csv")
    df = df[df["average_stop_duration"] >= 0]  # same cleaning step as your readiness module
 
    profiles = build_voc_profiles(df)
    print(f"\nAverage operational profile per vocation ({len(profiles)} vocations):")
    print(profiles.round(1).to_string())
 
    similarity_map = learn_voc_similarity(profiles)
 
    print("\nLearned vocation similarity (self + closest by actual behavior):")
    VOC_NAMES = {
        1: "Telecom", 2: "Beverage Delivery", 3: "Warehouse Delivery", 4: "Parcel Delivery",
        5: "School Bus", 6: "Linen Delivery", 7: "Refuse Pickup", 8: "Long Haul",
        10: "Mass Transit", 11: "Towing", 12: "Grocery Delivery", 13: "Port Drayage",
        14: "Food Delivery", 15: "Snow Plow", 16: "Utility", 18: "Local Delivery",
    }
    for voc_id, similar_list in similarity_map.items():
        names = [f"{v} ({VOC_NAMES.get(v, '?')})" for v in similar_list]
        print(f"  {voc_id} ({VOC_NAMES.get(voc_id, '?')}) -> {names}")
 
    with open(OUTPUT_PATH, "w") as f:
        json.dump(similarity_map, f, indent=2)
    print(f"\nSaved -> {OUTPUT_PATH}")

    '''


# In[55]:


def get_similar_voc_ids(voc_id: int) -> list:
    return VOC_SIMILARITY.get(voc_id, [voc_id])


# In[56]:


def filter_candidate_evs(ev_df, fleet_vehicle: dict):
    candidates = ev_df.copy()
    similar_vocs = get_similar_voc_ids(fleet_vehicle["voc_id"])

    # Primary: range (hard requirement) + voc_id within the learned similarity group
    filtered = candidates[
        (candidates["certified_range_km"] >= fleet_vehicle["distance_total"]) &
        (candidates["voc_id"].isin(similar_vocs))
    ]

    # Fallback: if no match even with vocation similarity, relax fully to
    # range only (the one true hard requirement). We do NOT add a type_id
    # constraint here, since type_id was never part of the primary filter.
    if filtered.empty:
        filtered = candidates[
            candidates["certified_range_km"] >= fleet_vehicle["distance_total"]
        ]

    if filtered.empty:
        return []

    return filtered


# In[ ]:


def calculate_score(ev: pd.Series, fleet: dict) -> float:
    """
    Compatibility score (0-100) for one EV against one fleet vehicle.
    Same weighting as your notebook: Type (25) + Class (15) + Range (25)
    + Charging (15) + Speed (15) = 80 max realistic ceiling most vehicles
    can reach without a perfect match on everything.
    """
    score = 0
 
   # 1. Vehicle Type (25)
    if ev["type_id"] == fleet["type_id"]:
        score += 15

    # 2. Vocation
    if ev["voc_id"] == fleet["voc_id"]:
        score += 15
    elif ev["voc_id"] in get_similar_voc_ids(fleet["voc_id"]):
        score += 5

    # 2. Vehicle Class (15)
    class_diff = abs(ev["class_id"] - fleet["class_id"])
    if class_diff == 0:
        score += 15
    elif class_diff <= 2 and ev["class_id"] > fleet["class_id"]:
        score += 10
    else:
        score += 0
 
    # 3. Range Suitability (25)
    # FIX: margin = surplus range the EV has beyond what's needed.
    # (original notebook had this flipped — since Step 1 already filters to
    # certified_range_km >= distance_total, the old formula made margin
    # always <=0, so every EV silently scored 0 here. This fix rewards EVs
    # with more comfortable range buffer, as intended.)
    margin = ev["certified_range_km"] - fleet["distance_total"]
    if margin >= fleet["distance_total"] * 0.30:
        score += 25
    elif margin >= fleet["distance_total"] * 0.15:
        score += 20
    elif margin >= 0:
        score += 15
    else:
        score += 0
 
    # 4. Charging Suitability (15)
    if fleet["percent_zero"] >= 45:
        if ev["ac_charge_hr"] <= 8:
            score += 10
        else:
            score += 7
    else:
        if ev["dc_fast_charge_min"] <= 60:
            score += 10
        elif ev["dc_fast_charge_min"] <= 120:
            score += 7
        else:
            score += 3
 
    # 5. Speed Compatibility (15)
    required_speed = fleet["driving_average_speed"]
    if ev["max_speed_kmph"] >= required_speed * 1.5:
        score += 15
    elif ev["max_speed_kmph"] >= required_speed:
        score += 10
    else:
        score += 0
 
    return round(score, 2)
 


# In[58]:


def recommend_top_ev(fleet_vehicle: dict, top_n: int = 3) -> list:
    filtered = filter_candidate_evs(ev_df, fleet_vehicle)

    if not len(filtered):
        return []

    filtered = filtered.copy()
    filtered["compatibility_score"] = filtered.apply(
        lambda row: calculate_score(row, fleet_vehicle), axis=1
    )
    filtered = filtered.sort_values(by="compatibility_score", ascending=False)
    top = filtered.head(top_n)

    result_cols = [
        "manufacturer", "model", "compatibility_score", "certified_range_km",
        "battery_kwh", "max_speed_kmph", "dc_fast_charge_min",
        "operating_cost_rs_per_km", "price_lakh",
    ]
    return top[result_cols].to_dict(orient="records")


# In[59]:


regional_df = pd.read_csv("datasets/regional_deploy.csv")


# In[60]:


def get_deployment_info(manufacturer: str, city: str) -> dict:
    """
    THE function your backend calls for Module 2b.
 
    manufacturer : from the EV the user selected (recommend_top_ev output)
    city         : from a frontend dropdown (list of supported cities below)
 
    Returns a dict, JSON-ready. If no data exists for that manufacturer/city
    combo, returns {"available": False, ...} instead of crashing — let the
    frontend decide how to display that.
    """
    match = regional_df[
        (regional_df["manufacturer"] == manufacturer) &
        (regional_df["city"].str.lower() == city.lower())
    ]
 
    if match.empty:
        return {
            "available": False,
            "message": f"No deployment information available for {manufacturer} in {city}.",
        }
 
    row = match.iloc[0]
    status = row["deployment_status"]
    status_label = STATUS_LABELS.get(status, DEFAULT_STATUS_LABEL)
 
    return {
        "available": True,
        "deployment_status": status,
        "status_label": status_label,
        "charging_stations": int(row["charging_stations"]),
        "fast_charging_available": row["fast_charging_available"],
        "service_centers": int(row["service_centers"]),
        "average_lead_time_days": int(row["average_lead_time_days"]),
        "spare_parts": row["spare_parts"],
    }
 
 
# Cities your frontend dropdown should offer (only these have deployment data)
SUPPORTED_CITIES = sorted(regional_df["city"].unique().tolist())
 



# In[61]:


if __name__ == "__main__":
    fleet_vehicle = {
        "class_id": 7, "voc_id": 10, "type_id": 5, "drive_id": 0, "fuel_id": 1,
        "trip_count": 4, "distance_total": 172.913326,
        "driving_average_speed": 21.88, "total_stops": 317,
        "average_stop_duration": 121.34, "percent_zero": 57.13,
    }
 
    print("Supported cities:", SUPPORTED_CITIES)
 
    top_evs = recommend_top_ev(fleet_vehicle, top_n=3)
    print("\nTop 3 recommended EVs:")
    for ev in top_evs:
        print(f"  {ev['manufacturer']} {ev['model']}  score={ev['compatibility_score']}")
 
    if top_evs:
        selected = top_evs[0]
        deployment = get_deployment_info(selected["manufacturer"], "Delhi")
        print(f"\nDeployment info for {selected['manufacturer']} in Delhi:")
        for k, v in deployment.items():
            print(f"  {k}: {v}")
 


# In[ ]:




