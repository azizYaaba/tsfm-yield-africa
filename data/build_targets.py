"""
Build the modeling-ready TARGET table for:
"In-Season Forecasting of Subnational Crop Yields in SSA: Cross-Country Transfer"

Output: experiment_targets_v1.2.csv  (one row per fnid x crop x season x year)
Predictor (NDVI/CHIRPS/ERA5) columns are NOT filled here - they come from a
separate Earth-Engine extraction keyed on (fnid, harvest_year, season_name).
"""
import pandas as pd, numpy as np
from pathlib import Path

CORE = ["Maize", "Sorghum", "Millet"]
SAT_START = 2001
MIN_YEARS, MIN_UNITS = 8, 5
AGG_LABELS = {"All (PS)", "none"}

TRAIN = {"Somalia","Kenya","Benin","Zambia","Ethiopia","Burkina Faso","Nigeria",
         "Malawi","Niger","Togo","Senegal","Tanzania, United Republic of","Ghana"}
VAL   = {"Angola","Zimbabwe","Chad","Lesotho","South Africa","Mauritania"}
HELD  = {"Congo, The Democratic Republic of the","Central African Republic",
         "Burundi","Uganda","Rwanda"}

df = pd.read_csv("public/hvstat_africa_data_v1.2.csv")
d = df[df["product"].isin(CORE) & (df["harvest_year"] >= SAT_START)].copy()
d = d[d["area"].notna() & d["production"].notna() & (d["area"] > 0)]

key = ["fnid","country","country_code","admin_1","admin_2","product",
       "season_name","planting_year","planting_month","harvest_year","harvest_month"]

def collapse(g):
    # If an aggregate-total row exists, trust it; else sum the sub-systems.
    agg = g[g["crop_production_system"].isin(AGG_LABELS)]
    src = agg if len(agg) else g
    area = src["area"].sum(); prod = src["production"].sum()
    return pd.Series({"area": area, "production": prod,
                      "yield": prod/area if area > 0 else np.nan,
                      "n_prod_systems": g["crop_production_system"].nunique(),
                      "qc_flag": int(g["qc_flag"].max())})

t = d.groupby(key, dropna=False).apply(collapse).reset_index()
t = t[t["yield"].notna() & (t["yield"] > 0)]

# per-crop usability + country role
usable_rows = []
for crop in CORE:
    c = t[t["product"] == crop]
    gc = c.groupby("country").agg(u=("fnid","nunique"), y=("harvest_year","nunique"))
    ok = gc[(gc.y >= MIN_YEARS) & (gc.u >= MIN_UNITS)].index
    usable_rows += [(crop, ctry) for ctry in ok]
usable_set = set(usable_rows)
t["usable"] = [ (r["product"], r["country"]) in usable_set for _, r in t.iterrows() ]

def role(ctry):
    if ctry in TRAIN: return "train"
    if ctry in VAL:   return "val"
    if ctry in HELD:  return "heldout"
    return "other"
t["split_role"] = t["country"].map(role)

# tidy column order + placeholder predictor columns for the EO join
pred_cols = ["ndvi_mean","ndvi_max","chirps_cum","chirps_anom","era5_t2m","era5_eto","soilmoist"]
for pc in pred_cols: t[pc] = np.nan

order = key + ["area","production","yield","n_prod_systems","qc_flag",
               "usable","split_role"] + pred_cols
t = t[order].sort_values(["product","country","fnid","harvest_year"])

Path("experiment").mkdir(exist_ok=True)
t.to_csv("experiment/experiment_targets_v1.2.csv", index=False)
t.to_parquet("experiment/experiment_targets_v1.2.parquet", index=False)

# splits manifest (maize-primary role counts, per crop)
man = (t.groupby(["product","split_role"])
        .agg(countries=("country","nunique"), units=("fnid","nunique"),
             rows=("yield","size")).reset_index())
man.to_csv("experiment/splits_manifest.csv", index=False)

print("TARGET ROWS:", len(t))
print("\nRole x crop (rows):")
print(t.pivot_table(index="split_role", columns="product", values="yield",
                    aggfunc="size", fill_value=0))
print("\nUsable rows only:", int(t["usable"].sum()),
      "| collapsed multi-system groups:", int((t.n_prod_systems>1).sum()))
print("\nHeld-out target countries present:", sorted(t[t.split_role=='heldout'].country.unique()))
print("Wrote experiment/experiment_targets_v1.2.{csv,parquet} + splits_manifest.csv")
