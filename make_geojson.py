import pandas as pd
import json

df = pd.read_csv('biomass_predictions_2026_2035.csv')
print(f"Loaded {len(df)} rows")
print(df.head())

# Group by location, collect all 10 years of predictions per point
features = []

for (lat, lon), group in df.groupby(['latitude', 'longitude']):
    group = group.sort_values('year')
    
    # Build predictions dict {2026: 120.3, 2027: 118.1, ...}
    predictions = {}
    for _, row in group.iterrows():
        predictions[int(row['year'])] = round(float(row['predicted_biomass']), 2)

    feature = {
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [lon, lat]
        },
        "properties": {
            "latitude": lat,
            "longitude": lon,
            "predictions": predictions,
            "avg_biomass": round(sum(predictions.values()) / len(predictions), 2)
        }
    }
    features.append(feature)

geojson = {
    "type": "FeatureCollection",
    "features": features
}

with open('biomass_predictions.geojson', 'w') as f:
    json.dump(geojson, f, indent=2)

print(f"Saved {len(features)} locations to biomass_predictions.geojson")