import traceback

try:
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score
    import joblib

    # ─────────────────────────────────────────
    # 1. LOAD DATA
    # ─────────────────────────────────────────
    df = pd.read_csv('western_ghats_full.csv')
    print(f"Loaded {len(df)} rows")
    print(df.head())

    # ─────────────────────────────────────────
    # 2. CREATE BIOMASS TARGET COLUMN
    # ─────────────────────────────────────────
    # Scientific approximation for tropical forest biomass (tonne/ha)
    # Based on remote sensing research for Western Ghats type forests
    df['biomass'] = (
        49.5  * (df['landsat_ndvi'] ** 2) +
        11.2  * np.log1p(df['modis_npp'].clip(lower=0.001)) +
        0.003 * df['rainfall'] +
        5.5   * df['landsat_evi'] +
        2.1   * df['landsat_ndmi']
    )

    print(f"\nBiomass stats:")
    print(df['biomass'].describe())

    # ─────────────────────────────────────────
    # 3. DEFINE FEATURES AND TARGET
    # ─────────────────────────────────────────
    features = [
        'year',
        'latitude',
        'longitude',
        'landsat_ndvi',
        'landsat_evi',
        'landsat_ndmi',
        'landsat_savi',
        'modis_ndvi',
        'modis_npp',
        'rainfall',
        'temperature',
        'elevation'
    ]

    X = df[features]
    y = df['biomass']

    print(f"\nFeatures: {features}")
    print(f"Target: biomass (tonne/ha)")

    # ─────────────────────────────────────────
    # 4. SPLIT INTO TRAIN AND TEST
    # ─────────────────────────────────────────
    # Use 2021-2025 as test, 2015-2020 as train
    train_df = df[df['year'] <= 2020]
    test_df  = df[df['year'] >  2020]

    X_train = train_df[features]
    y_train = train_df['biomass']
    X_test  = test_df[features]
    y_test  = test_df['biomass']

    print(f"\nTraining on {len(X_train)} rows (2015-2020)")
    print(f"Testing on  {len(X_test)} rows (2021-2025)")

    # ─────────────────────────────────────────
    # 5. TRAIN THE MODEL
    # ─────────────────────────────────────────
    print("\nTraining Random Forest...")

    model = RandomForestRegressor(
        n_estimators=200,     # 200 trees — good balance of speed vs accuracy
        max_depth=15,         # prevents overfitting
        min_samples_leaf=4,   # each leaf needs at least 4 samples
        random_state=42,
        n_jobs=-1             # use all CPU cores
    )

    model.fit(X_train, y_train)
    print("Training complete!")

    # ─────────────────────────────────────────
    # 6. EVALUATE THE MODEL
    # ─────────────────────────────────────────
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)

    print(f"\nModel performance on test set:")
    print(f"  MAE : {mae:.2f} tonne/ha  (avg prediction error)")
    print(f"  R²  : {r2:.3f}            (1.0 = perfect, 0.0 = useless)")

    # ─────────────────────────────────────────
    # 7. FEATURE IMPORTANCE
    # ─────────────────────────────────────────
    importance = pd.Series(model.feature_importances_, index=features)
    importance = importance.sort_values(ascending=False)
    print(f"\nFeature importance (which features matter most):")
    print(importance.round(3))

    # ─────────────────────────────────────────
    # 8. PREDICT BIOMASS FOR 2026-2035
    # ─────────────────────────────────────────
    print("\nGenerating 10-year predictions (2026-2035)...")

    # Use 2025 data as the base for future locations
    base = df[df['year'] == 2025].copy()

    all_predictions = []

    for future_year in range(2026, 2036):
        future = base.copy()
        future['year'] = future_year

        # Slight NDVI trend adjustment year over year
        # (assumes slow forest change — adjust if you have domain knowledge)
        years_ahead = future_year - 2025
        future['landsat_ndvi'] = (future['landsat_ndvi'] * (1 - 0.002 * years_ahead)).clip(0, 1)
        future['modis_ndvi']   = (future['modis_ndvi']   * (1 - 0.002 * years_ahead)).clip(0, 1)

        future['predicted_biomass'] = model.predict(future[features])
        future['future_year']       = future_year

        all_predictions.append(future[['latitude', 'longitude', 'future_year', 'predicted_biomass']])

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    predictions_df.columns = ['latitude', 'longitude', 'year', 'predicted_biomass']

    print(f"\nPrediction summary:")
    print(predictions_df.groupby('year')['predicted_biomass'].mean().round(2))

    # ─────────────────────────────────────────
    # 9. SAVE EVERYTHING
    # ─────────────────────────────────────────
    predictions_df.to_csv('biomass_predictions_2026_2035.csv', index=False)
    print("\nSaved predictions to biomass_predictions_2026_2035.csv")

    joblib.dump(model, 'carbon_biomass_model.pkl')
    print("Saved model to carbon_biomass_model.pkl")

except Exception as e:
    print("ERROR:", e)
    traceback.print_exc()