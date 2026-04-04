import json
import pandas as pd

# Check 1: CSV
df = pd.read_csv('biomass_predictions_2026_2035.csv')
print("=== CSV CHECK ===")
print(df.groupby('year')['predicted_biomass'].agg(['min','max','mean']).round(2))

# Check 2: GeoJSON
with open('biomass_predictions.geojson') as f:
    gj = json.load(f)

print("\n=== GEOJSON CHECK ===")
print(f"Total features: {len(gj['features'])}")

# Print first feature's predictions
first = gj['features'][0]['properties']['predictions']
print(f"\nFirst location predictions:")
for year, val in first.items():
    print(f"  {year}: {val}")

print(f"\nKey types: {[type(k).__name__ for k in list(first.keys())[:3]]}")