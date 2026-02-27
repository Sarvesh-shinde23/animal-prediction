import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# ==========================================
# 1. THE "PRETRAINED" HISTORICAL DATA
# ==========================================
# Instead of random numbers, we define clear patterns based on real wildlife behavior.
# 0 = Low Risk, 1 = Medium Risk, 2 = High Risk
data = {
    'land_use':         ['Forest', 'Forest', 'Forest Edge', 'Agriculture', 'Urban', 'Waterhole', 'Forest Edge', 'Agriculture', 'Forest', 'Urban'],
    'dist_to_water_km': [10.5,      12.0,     0.5,           1.2,           5.0,     0.1,         0.8,           2.5,           15.0,     8.0],
    'dist_to_village_km':[20.0,     18.0,     1.0,           0.5,           0.0,     10.0,        2.0,           0.8,           25.0,     0.2],
    'season':           ['Winter', 'Summer', 'Summer',      'Summer',      'Winter','Summer',    'Monsoon',     'Winter',      'Monsoon','Summer'],
    'is_migration_route':[0,        0,        1,             1,             0,       1,           1,             0,             0,        0],
    'conflict_risk':    ['Low',    'Low',    'High',        'High',        'Low',   'High',      'Medium',      'Medium',      'Low',    'Low']
}

# Expand this pattern to 1000 rows to make the model robust
df = pd.DataFrame(data)
df = df.sample(1000, replace=True, random_state=42).reset_index(drop=True)

# Add some noise so it's not a perfect duplicate
df['dist_to_water_km'] += np.random.normal(0, 0.5, 1000)
df['dist_to_village_km'] += np.random.normal(0, 0.5, 1000)

print("✅ Historical Data Loaded: 1000 records")

# ==========================================
# 2. PREPROCESSING & TRAINING
# ==========================================
# Encoders
le_land = LabelEncoder()
df['land_use_code'] = le_land.fit_transform(df['land_use'])

le_season = LabelEncoder()
df['season_code'] = le_season.fit_transform(df['season'])

le_risk = LabelEncoder()
y = le_risk.fit_transform(df['conflict_risk']) # Target

# Features
X = df[['land_use_code', 'dist_to_water_km', 'dist_to_village_km', 'season_code', 'is_migration_route']]

# Train Model
print("⏳ Training Random Forest Model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X, y)

# ==========================================
# 3. SAVE THE "BRAIN"
# ==========================================
# We save the Model AND the Encoders (so the main app knows that "Forest" = 0)
artifacts = {
    'model': rf_model,
    'le_land': le_land,
    'le_season': le_season,
    'le_risk': le_risk
}

joblib.dump(artifacts, 'hwc_risk_model.joblib')
print("🎉 Model saved as 'hwc_risk_model.joblib'. You can now use this in your dashboard.")