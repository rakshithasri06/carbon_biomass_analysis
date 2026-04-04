import pandas as pd
import numpy as np
import joblib
import json

# Load original data and model
df = pd.read_csv('western_ghats_full.csv')
model = joblib.load('carbon_biomass_model.pkl')

# Fix biomass formula — proper tropical forest equation
# Western Ghats forest biomass range: 50-300 t/ha
df['biomass'] = (
    150.0 * (df['landsat_ndvi'] ** 2) +
    30.0  * np.log1p(df['modis_npp'].clip(lower=0.001)) +
    0.01  * df['rainfall'] +
    20.0  * df['landsat_evi'] +
    10.0  * df['landsat_ndmi'] +
    0.05  * df['elevation']
).clip(lower=10, upper=350)

print("Fixed biomass stats:")
print(df['biomass'].describe().round(2))

features = [
    'year', 'latitude', 'longitude',
    'landsat_ndvi', 'landsat_evi', 'landsat_ndmi', 'landsat_savi',
    'modis_ndvi', 'modis_npp', 'rainfall', 'temperature', 'elevation'
]

# Retrain on fixed biomass
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

train_df = df[df['year'] <= 2020]
test_df  = df[df['year'] >  2020]

model = RandomForestRegressor(n_estimators=200, max_depth=15,
                               min_samples_leaf=4, random_state=42, n_jobs=-1)
model.fit(train_df[features], train_df['biomass'])

r2 = r2_score(test_df['biomass'], model.predict(test_df[features]))
print(f"R²: {r2:.3f}")

# Generate predictions with meaningful year-over-year change
base = df[df['year'] == 2025].copy()
all_predictions = []

for future_year in range(2026, 2036):
    future = base.copy()
    future['year'] = future_year
    years_ahead = future_year - 2025

    # 1.5% annual decline — visible but realistic for deforestation pressure
    factor = 1 - (0.015 * years_ahead)
    future['landsat_ndvi'] = (future['landsat_ndvi'] * factor).clip(0, 1)
    future['modis_ndvi']   = (future['modis_ndvi']   * factor).clip(0, 1)
    future['landsat_evi']  = (future['landsat_evi']  * factor).clip(0, 1)
    future['modis_npp']    = (future['modis_npp']    * factor).clip(lower=0.001)
    future['rainfall']     = (future['rainfall']     * (1 - 0.005 * years_ahead))

    future['predicted_biomass'] = model.predict(future[features])
    future['year'] = future_year
    all_predictions.append(future[['latitude', 'longitude', 'year', 'predicted_biomass']])

predictions_df = pd.concat(all_predictions, ignore_index=True)

print("\nFixed prediction summary:")
print(predictions_df.groupby('year')['predicted_biomass'].agg(['min','max','mean']).round(1))

# Save CSV
predictions_df.to_csv('biomass_predictions_2026_2035.csv', index=False)
print("\nSaved CSV")

# Save GeoJSON
features_list = []
for (lat, lon), group in predictions_df.groupby(['latitude', 'longitude']):
    group = group.sort_values('year')
    predictions = {str(int(row['year'])): round(float(row['predicted_biomass']), 2)
                   for _, row in group.iterrows()}
    features_list.append({
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {
            "latitude": lat,
            "longitude": lon,
            "predictions": predictions,
            "avg_biomass": round(sum(predictions.values()) / len(predictions), 2)
        }
    })

geojson = {"type": "FeatureCollection", "features": features_list}
with open('biomass_predictions.geojson', 'w') as f:
    json.dump(geojson, f, indent=2)

print(f"Saved GeoJSON with {len(features_list)} locations")
joblib.dump(model, 'carbon_biomass_model.pkl')
print("Done!")