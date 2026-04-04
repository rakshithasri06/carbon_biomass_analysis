import ee
import pandas as pd

ee.Initialize(project='rakshibot-wskh')

# Western Ghats bounding box
western_ghats = ee.Geometry.Rectangle([74.0, 8.0, 78.0, 15.5])

years = list(range(2015, 2026))

# ─────────────────────────────────────────
# 1. ELEVATION (SRTM) — pulled once, not per year
# ─────────────────────────────────────────
srtm = ee.Image('USGS/SRTMGL1_003').select('elevation')
print("Elevation ready")

# ─────────────────────────────────────────
# 2. SAMPLE POINTS — fixed grid across region
# ─────────────────────────────────────────
sample_points = ee.Image.random(seed=42).sample(
    region=western_ghats,
    scale=5000,       # one point every 5km
    numPixels=500,
    seed=42,
    geometries=True
)
print(f"Sample points created")

# ─────────────────────────────────────────
# 3. HELPER — extract values at sample points
# ─────────────────────────────────────────
def extract_values(image, points, band_names):
    sampled = image.select(band_names).sampleRegions(
        collection=points,
        scale=1000,
        geometries=True
    )
    features = sampled.getInfo()['features']
    rows = []
    for f in features:
        coords = f['geometry']['coordinates']
        row = {
            'longitude': coords[0],
            'latitude':  coords[1],
        }
        for band in band_names:
            row[band] = f['properties'].get(band, None)
        rows.append(row)
    return rows

# ─────────────────────────────────────────
# 4. MAIN LOOP — one year at a time
# ─────────────────────────────────────────
all_data = []

for year in years:
    print(f"\nProcessing {year}...")
    start = f'{year}-01-01'
    end   = f'{year}-12-31'

    # --- Landsat 8 + 9 merged ---
    l8 = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
          .filterBounds(western_ghats)
          .filterDate(start, end)
          .filter(ee.Filter.lt('CLOUD_COVER', 10)))

    l9 = (ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
          .filterBounds(western_ghats)
          .filterDate(start, end)
          .filter(ee.Filter.lt('CLOUD_COVER', 10)))

    landsat = l8.merge(l9)

    if landsat.size().getInfo() == 0:
        print(f"  No Landsat data for {year}, skipping...")
        continue

    landsat_img = landsat.median()

    # Landsat NDVI
    ndvi_l = landsat_img.normalizedDifference(['SR_B5', 'SR_B4']).rename('landsat_ndvi')

    # Landsat EVI
    evi = landsat_img.expression(
        '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))', {
            'NIR':  landsat_img.select('SR_B5'),
            'RED':  landsat_img.select('SR_B4'),
            'BLUE': landsat_img.select('SR_B2')
        }).rename('landsat_evi')

    # Landsat NDMI (moisture)
    ndmi = landsat_img.normalizedDifference(['SR_B5', 'SR_B6']).rename('landsat_ndmi')

    # Landsat SAVI
    savi = landsat_img.expression(
        '1.5 * (NIR - RED) / (NIR + RED + 0.5)', {
            'NIR': landsat_img.select('SR_B5'),
            'RED': landsat_img.select('SR_B4')
        }).rename('landsat_savi')

    # Combine all Landsat bands
    landsat_combined = ndvi_l.addBands(evi).addBands(ndmi).addBands(savi)

    # --- MODIS NDVI ---
    modis_ndvi_img = (ee.ImageCollection('MODIS/061/MOD13A3')
                      .filterBounds(western_ghats)
                      .filterDate(start, end)
                      .select('NDVI')
                      .mean()
                      .multiply(0.0001)   # scale factor
                      .rename('modis_ndvi'))

    # --- MODIS NPP ---
    modis_npp_img = (ee.ImageCollection('MODIS/061/MOD17A3HGF')
                     .filterBounds(western_ghats)
                     .filterDate(start, end)
                     .select('Npp')
                     .mean()
                     .multiply(0.0001)    # scale factor (gC/m²/year)
                     .rename('modis_npp'))

    # --- Rainfall (CHIRPS) ---
    rainfall_img = (ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
                    .filterBounds(western_ghats)
                    .filterDate(start, end)
                    .select('precipitation')
                    .sum()               # total annual rainfall in mm
                    .rename('rainfall'))

    # --- Temperature (ERA5) ---
    temp_img = (ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
                .filterBounds(western_ghats)
                .filterDate(start, end)
                .select('temperature_2m')
                .mean()
                .subtract(273.15)        # convert Kelvin to Celsius
                .rename('temperature'))

    # --- Stack everything into one image ---
    full_image = (landsat_combined
                  .addBands(modis_ndvi_img)
                  .addBands(modis_npp_img)
                  .addBands(rainfall_img)
                  .addBands(temp_img)
                  .addBands(srtm))

    # --- Sample at fixed points ---
    sampled = full_image.sampleRegions(
        collection=sample_points,
        scale=1000,
        geometries=True
    )

    features = sampled.getInfo()['features']

    for f in features:
        coords = f['geometry']['coordinates']
        props  = f['properties']
        props['year']      = year
        props['longitude'] = coords[0]
        props['latitude']  = coords[1]
        all_data.append(props)

    print(f"  Collected {len(features)} points for {year}")

# ─────────────────────────────────────────
# 5. SAVE TO CSV
# ─────────────────────────────────────────
df = pd.DataFrame(all_data)
df.dropna(inplace=True)

# Reorder columns nicely
cols = ['year', 'longitude', 'latitude',
        'landsat_ndvi', 'landsat_evi', 'landsat_ndmi', 'landsat_savi',
        'modis_ndvi', 'modis_npp',
        'rainfall', 'temperature', 'elevation']
df = df[[c for c in cols if c in df.columns]]

print(f"\nFinal dataset: {df.shape[0]} rows x {df.shape[1]} columns")
print(df.head())

df.to_csv('western_ghats_full.csv', index=False)
print("Saved to western_ghats_full.csv")
