#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

battery_df = pd.read_csv("datasets/battery_database.csv")
fleet_df = pd.read_csv("datasets/fleet_useful.csv")


# In[2]:


def compute_stress_factor(total_stops, driving_average_speed,
                            total_elevation_gained, max_road_grade):
    
    stress_factor = 1.0
 
    if total_stops >= 135:
        stress_factor += 0.15
    elif total_stops >= 80:
        stress_factor += 0.08
 
    if driving_average_speed <= 20.05:
        stress_factor += 0.15
    elif driving_average_speed <= 24.17:
        stress_factor += 0.08
 
    if total_elevation_gained >= 3898:
        stress_factor += 0.10
    elif total_elevation_gained >= 2006:
        stress_factor += 0.05
 
    if max_road_grade >= 0.167:
        stress_factor += 0.10
    elif max_road_grade >= 0.116:
        stress_factor += 0.05
 
    return round(min(stress_factor, 1.50), 3)
 


# In[3]:


def get_battery_projection(fleet_vehicle, selected_model, vehicle_age, odometer, years_ahead=5):
    """
    fleet_vehicle : dict — the SAME record already collected once on the
                    frontend form for readiness/recommendation. Must contain:
                    total_stops, driving_average_speed, total_elevation_gained,
                    max_road_grade (plus whatever other fields those modules use,
                    ignored here).
    selected_model: the EV model string — comes from Module 2's recommendation
                    output, NOT typed by the user again.
    vehicle_age, odometer : the only two fields genuinely new to this module —
                    not present in fleet_useful, so these are the only extra
                    inputs the frontend needs to collect."""
    
    battery_match = battery_df[
        battery_df["model"].str.lower() == selected_model.lower()
    ]
    if battery_match.empty:
        raise ValueError("Battery data not found!")
    battery = battery_match.iloc[0]
 
    # ── Section 3 (Image 5) — compute stress factor FIRST ─────────────────
    # pulled straight from the shared fleet record, nothing re-asked of the user
    stress_factor = compute_stress_factor(
        fleet_vehicle["total_stops"],
        fleet_vehicle["driving_average_speed"],
        fleet_vehicle["total_elevation_gained"],
        fleet_vehicle["max_road_grade"],
    )
 
    # ── Section 2 (Image 2) — EFC, calendar fade, cycle fade ─────────────
    battery_range = battery["certified_range_km"]
    efc = odometer / battery_range
 
    calendar_fade = vehicle_age * battery["calendar_fade_per_year_percent"]
    cycle_fade = efc * battery["cycle_fade_per_efc_percent"] * stress_factor  # stress_factor now applied
 
    # ── Section 4 (Image 3) — total degradation, current SoH, health ─────
    total_degradation = calendar_fade + cycle_fade
    initial_soh = battery["battery_initial_soh"]
    current_soh = max(0, initial_soh - total_degradation)
 
    if current_soh >= 90:
        health = "Excellent"
    elif current_soh >= 80:
        health = "Good"
    elif current_soh >= 70:
        health = "Moderate"
    else:
        health = "Poor"
 
    # ── Section 5 (Images 6,7) — future projection loop ───────────────────
    annual_distance = odometer / vehicle_age
    annual_efc = annual_distance / battery_range
    annual_cycle_fade = annual_efc * battery["cycle_fade_per_efc_percent"] * stress_factor
    annual_calendar_fade = battery["calendar_fade_per_year_percent"]
 
    future_years, future_soh = [], []
    current = current_soh
    for year in range(1, years_ahead + 1):
        current -= (annual_calendar_fade + annual_cycle_fade)
        current = max(current, 0)
        future_years.append(year)
        future_soh.append(round(current, 2))
 
    # ── Section 6 (Images 7,8) — estimated range + return as dict ────────
    estimated_range = [round(battery_range * soh / 100, 1) for soh in future_soh]
 
    projection = [
        {"year": y, "predicted_soh_percent": s, "estimated_range_km": r}
        for y, s, r in zip(future_years, future_soh, estimated_range)
    ]
 
    return {
        "current_soh_percent": round(current_soh, 2),
        "battery_health": health,
        "stress_factor": stress_factor,
        "projection": projection,
    }
 


# In[4]:


if __name__ == "__main__":
    # This dict is what the frontend already sent at the very start of the
    # flow — same object used by readiness_score() and recommend_ev()
    fleet_vehicle = {
        "total_stops": 317,
        "driving_average_speed": 21.88,
        "total_elevation_gained": 11801.59,
        "max_road_grade": 0.18,
        # ... other fields like class_id, distance_total etc. also live here,
        # just unused by this particular function
    }
 
    # selected_model would come from Module 2's recommendation output, e.g.
    # recommendation = get_recommendation(fleet_vehicle); selected_model = recommendation["top_ev"]
    selected_model = "Ace EV"
 
    result = get_battery_projection(
        fleet_vehicle=fleet_vehicle,
        selected_model=selected_model,
        vehicle_age=3,       # <- only NEW field, from frontend
        odometer=56000,      # <- only NEW field, from frontend
        years_ahead=5,
    )
 
    print("Stress factor      :", result["stress_factor"])
    print("Current SoH         :", result["current_soh_percent"], "%")
    print("Battery Health      :", result["battery_health"])
    print("\nYear-by-year projection:")
    for row in result["projection"]:
        print(f"  Year {row['year']}: SoH {row['predicted_soh_percent']}%  "
              f"Range {row['estimated_range_km']} km")
 


# In[ ]:




