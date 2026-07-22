#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt


# In[2]:


ev_df = pd.read_csv("datasets/ev database.csv")
ice_df = pd.read_csv("datasets/ice_reference.csv")
cost_df = pd.read_csv("datasets/cost_constants.csv")
cost_constants = dict(zip(cost_df["parameter"], cost_df["value"]))


# In[3]:


ASSUMED_TRACKING_DAYS = 7
MILES_TO_KM = 1.60934
EV_INSURANCE_PERCENT = 3.0            # EV insurance not in dataset -> assumption
BATTERY_SOH_THRESHOLD = 80.0          # industry-standard EOL for EV batteries


# carbon emission tracking 
# 

# In[4]:


GRID_EMISSION_FACTOR_KG_PER_KWH = 0.710   # CEA Version 21.0, FY 2024-25
DIESEL_EMISSION_FACTOR_KG_PER_LITRE = 2.68  # IPCC standard
 
 
def compute_co2_savings(
    annual_distance_km: float,
    ev_battery_kwh: float,
    ev_certified_range_km: float,
    ice_mileage_kmpl: float,
    years: int = 5,
) -> dict:
    """
    Returns annual and N-year CO2 emissions for both vehicle types, and
    the resulting savings from switching to EV.
 
    ev_battery_kwh, ev_certified_range_km : from ev_database (same fields
        already used in calculate_tco() for energy cost)
    ice_mileage_kmpl : from ice_reference (same field already used for
        fuel cost)
    """
    # ---- EV: grid electricity emissions ----
    ev_kwh_per_km = ev_battery_kwh / ev_certified_range_km
    ev_kwh_per_year = annual_distance_km * ev_kwh_per_km
    ev_co2_kg_per_year = ev_kwh_per_year * GRID_EMISSION_FACTOR_KG_PER_KWH
 
    # ---- ICE: diesel combustion emissions ----
    ice_litres_per_year = annual_distance_km / ice_mileage_kmpl
    ice_co2_kg_per_year = ice_litres_per_year * DIESEL_EMISSION_FACTOR_KG_PER_LITRE
 
    # ---- Savings ----
    co2_saved_kg_per_year = ice_co2_kg_per_year - ev_co2_kg_per_year
    co2_saved_kg_total = co2_saved_kg_per_year * years
 
    return {
        "annual_ev_co2_kg": round(ev_co2_kg_per_year, 1),
        "annual_ice_co2_kg": round(ice_co2_kg_per_year, 1),
        "annual_co2_saved_kg": round(co2_saved_kg_per_year, 1),
        f"total_{years}yr_co2_saved_kg": round(co2_saved_kg_total, 1),
        f"total_{years}yr_co2_saved_tonnes": round(co2_saved_kg_total / 1000, 2),
        # a relatable equivalent — nice for the demo/pitch
        "equivalent_trees_planted_per_year": round(co2_saved_kg_per_year / 21, 0),
        # 1 mature tree absorbs ~21kg CO2/year — commonly cited EPA/forestry figure
        "sources": {
            "grid_emission_factor_kg_per_kwh": GRID_EMISSION_FACTOR_KG_PER_KWH,
            "grid_emission_factor_source": "CEA CO2 Baseline Database v21.0, FY2024-25",
            "diesel_emission_factor_kg_per_litre": DIESEL_EMISSION_FACTOR_KG_PER_LITRE,
            "diesel_emission_factor_source": "IPCC 2006 Guidelines, Vol 2: Energy",
        },
    }
 


# tco calculator
# 

# In[5]:


def calculate_tco(fleet_vehicle, selected_model, selected_manufacturer,
                    battery_projection, years=5):
    """
    fleet_vehicle        : dict — SAME record already collected for readiness/
                            recommendation/battery. Uses distance_total.
    selected_model,
    selected_manufacturer: from Module 2's recommendation output
    battery_projection    : dict — output of get_battery_projection() (Module 3)
    years                 : how many years to project (default 5)
 
    Returns a dict: {"yearly": DataFrame, "summary": dict}
    """
 
    # ---- annual distance, scaled from the short tracking window ----
    # distance_total is in MILES in the raw data -> convert to km first
    # (cast to float defensively — frontend/JSON input often arrives as a
    # string, e.g. "70.05" instead of 70.05, which breaks the math below)
    distance_total_km = float(fleet_vehicle["distance_total"]) * MILES_TO_KM
    daily_avg_distance = distance_total_km / ASSUMED_TRACKING_DAYS
    annual_distance_km = daily_avg_distance * 365
 
    # ---- selected EV ----
    ev_match = ev_df[
        (ev_df["model"] == selected_model) &
        (ev_df["manufacturer"] == selected_manufacturer)
    ]
    if ev_match.empty:
        raise ValueError(f"EV not found: {selected_manufacturer} {selected_model}")
    ev = ev_match.iloc[0]
 
    # ---- matching ICE equivalent, same class_id ----
    ice_match = ice_df[ice_df["class_id"] == ev["class_id"]]
    if ice_match.empty:
        raise ValueError(f"No ICE equivalent found for class_id={ev['class_id']}")
    ice = ice_match.iloc[0]
 
    # ---- upfront cost ----
    # .astype(float) guards against any stray text value elsewhere in the
    # column silently turning the whole column into strings (pandas 'object'
    # dtype) — a common issue when CSVs/xlsx get hand-edited
    ev_price = float(ev["price_lakh"]) * 100000
    ice_price = float(ice["purchase_price_lakh"]) * 100000
    ev_price_after_subsidy = ev_price * (1 - cost_constants["subsidy_percent"] / 100)

    # ---- annual distance: pulled directly from ice_reference's new column,
    # matched by class_id — no more guessing/asking the user separately
    annual_distance_km = float(ice["annual_km_run"])

    # ---- per-km running costs ----
    ev_kwh_per_km = float(ev["battery_kwh"]) / float(ev["certified_range_km"])
    ev_energy_cost_per_km = ev_kwh_per_km * cost_constants["electricity_price_rs_per_kwh"]
    ev_maintenance_per_km = float(ev["operating_cost_rs_per_km"])

    ice_fuel_cost_per_km = cost_constants["diesel_price_rs_per_litre"] / float(ice["mileage_kmpl"])
    ice_maintenance_per_km = float(ice["maintenance_rs_per_km"])

    # ---- insurance ----
    ev_insurance_per_year = ev_price * (EV_INSURANCE_PERCENT / 100)
    ice_insurance_per_year = float(ice["insurance_per_year"])

    # ---- battery replacement year, from Module 3's output ----
    battery_replacement_year = None
    for row in battery_projection["projection"]:
        if row["predicted_soh_percent"] < BATTERY_SOH_THRESHOLD:
            battery_replacement_year = row["year"]
            break
    battery_replacement_cost = float(ev["battery_kwh"]) * cost_constants["battery_cost_rs_per_kwh"]

    # ---- year-by-year table ----
    records = []
    cumulative_ev = ev_price_after_subsidy
    cumulative_ice = ice_price

    for year in range(1, years + 1):
        ev_energy_cost = annual_distance_km * ev_energy_cost_per_km
        ev_maintenance_cost = annual_distance_km * ev_maintenance_per_km
        ev_battery_cost = battery_replacement_cost if year == battery_replacement_year else 0
        ev_year_total = ev_energy_cost + ev_maintenance_cost + ev_insurance_per_year + ev_battery_cost

        ice_fuel_cost = annual_distance_km * ice_fuel_cost_per_km
        ice_maintenance_cost = annual_distance_km * ice_maintenance_per_km
        ice_year_total = ice_fuel_cost + ice_maintenance_cost + ice_insurance_per_year

        cumulative_ev += ev_year_total
        cumulative_ice += ice_year_total

        records.append({
            "year": year,
            "ev_cost": round(ev_year_total),
            "ice_cost": round(ice_year_total),
            "cumulative_ev": round(cumulative_ev),
            "cumulative_ice": round(cumulative_ice),
        })

    yearly_df = pd.DataFrame(records)

    # ---- resale value at end of period, using ice_reference's resale_percent
    # (EV resale assumed 5 points lower than ICE's — battery-life uncertainty
    # is a documented, standard assumption in EV resale markets)
    resale_pct = float(ice["resale_percent_5yr"])
    ice_resale_value = ice_price * (resale_pct / 100)
    ev_resale_value = ev_price * (max(resale_pct - 5, 0) / 100)

    final_ev_cost = yearly_df["cumulative_ev"].iloc[-1] - ev_resale_value
    final_ice_cost = yearly_df["cumulative_ice"].iloc[-1] - ice_resale_value

    # ---- breakeven + savings ----
    breakeven_row = yearly_df[yearly_df["cumulative_ev"] < yearly_df["cumulative_ice"]]
    breakeven_year = int(breakeven_row.iloc[0]["year"]) if not breakeven_row.empty else None
    total_savings = final_ice_cost - final_ev_cost

    summary = {
        "annual_distance_km": round(annual_distance_km),
        "ev_model": ev["model"],
        "ice_model": ice["representative_model"],
        "ev_upfront_price": round(ev_price),
        "ice_upfront_price": round(ice_price),
        "battery_replacement_year": battery_replacement_year,
        "breakeven_year": breakeven_year,
        "ev_resale_value": round(ev_resale_value),
        "ice_resale_value": round(ice_resale_value),
        f"total_{years}yr_savings_with_ev": round(total_savings),
    }

    return {"yearly": yearly_df, "summary": summary}


# In[6]:


def plot_tco(result, save_path=None):
    """Cumulative cost comparison chart — for testing/demo, not per-request backend use."""
    yearly_df = result["yearly"]
    breakeven_year = result["summary"]["breakeven_year"]
 
    plt.figure(figsize=(8, 5))
    plt.plot(yearly_df["year"], yearly_df["cumulative_ev"], marker="o", linewidth=2, label="EV", color="#2e8b57")
    plt.plot(yearly_df["year"], yearly_df["cumulative_ice"], marker="o", linewidth=2, label="ICE", color="#c0392b")
 
    if breakeven_year:
        plt.axvline(x=breakeven_year, color="orange", linestyle="--", linewidth=1, label=f"Breakeven (Year {breakeven_year})")
 
    plt.title("Cumulative Cost of Ownership: EV vs ICE")
    plt.xlabel("Year")
    plt.ylabel("Cumulative Cost (Rs)")
    plt.xticks(yearly_df["year"])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
 


# In[7]:


# ------------------------------------------------------------
if __name__ == "__main__":
    fleet_vehicle = {
        "distance_total": 100.05,   # from the original fleet input form
    }
 
    selected_model = "Rage+"
    selected_manufacturer = "Omega Seiki"
 
    # would really come from: battery_result = get_battery_projection(...)
    battery_projection = {
        "projection": [
            {"year": 1, "predicted_soh_percent": 88.68},
            {"year": 2, "predicted_soh_percent": 85.86},
            {"year": 3, "predicted_soh_percent": 83.03},
            {"year": 4, "predicted_soh_percent": 80.20},
            {"year": 5, "predicted_soh_percent": 77.37},
        ]
    }
 
    result = calculate_tco(
        fleet_vehicle=fleet_vehicle,
        selected_model=selected_model,
        selected_manufacturer=selected_manufacturer,
        battery_projection=battery_projection,
        years=5,
    )
 
    print("Summary:")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
 
    print("\nYear-by-year:")
    print(result["yearly"].to_string(index=False))
 
    plot_tco(result, save_path="tco_comparison.png")

    result = compute_co2_savings(
        annual_distance_km=15000,
        ev_battery_kwh=21.3,
        ev_certified_range_km=154,
        ice_mileage_kmpl=21,
        years=5,
    )
    print("CO2 Tracking Result:")
    for k, v in result.items():
        print(f"  {k}: {v}")
 


# In[ ]:





# In[ ]:





# In[ ]:




