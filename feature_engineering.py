import pandas as pd
import numpy as np
import pvlib

# Load merged data
df = pd.read_csv('merged.csv', parse_dates=['DATE_TIME'])
df = df.sort_values('DATE_TIME').reset_index(drop=True)

# Time features
df['hour'] = df['DATE_TIME'].dt.hour
df['minute'] = df['DATE_TIME'].dt.minute
df['day_of_year'] = df['DATE_TIME'].dt.dayofyear
df['month'] = df['DATE_TIME'].dt.month

# Cyclical encoding so model understands hour 23 is close to hour 0
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['day_sin']  = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['day_cos']  = np.cos(2 * np.pi * df['day_of_year'] / 365)

# Solar angle features via pvlib 
# Plant 1 is located in India (approximate coordinates)
lat, lon = 17.0, 77.0
location = pvlib.location.Location(latitude=lat, longitude=lon, tz='Asia/Kolkata')
solar_pos = location.get_solarposition(df['DATE_TIME'])
df['solar_elevation'] = solar_pos['elevation'].values
df['solar_azimuth']   = solar_pos['azimuth'].values
df['solar_zenith']    = solar_pos['zenith'].values

# Clip negative elevation (night time) to 0
df['solar_elevation_clipped'] = df['solar_elevation'].clip(lower=0)

# Interaction features
# Note: MODULE_TEMPERATURE excluded — it rises because of power generation
# (proxy for target), not a true weather input
df['irr_x_elevation'] = df['IRRADIATION'] * df['solar_elevation_clipped']
df['irr_x_temp']      = df['IRRADIATION'] * df['AMBIENT_TEMPERATURE']
df['irr_squared']     = df['IRRADIATION'] ** 2
df['temp_x_elevation']= df['AMBIENT_TEMPERATURE'] * df['solar_elevation_clipped']

# Rolling stats on ambient temperature only
# Captures recent weather stability without leaking from target
for window in [4, 8]:
    df[f'amb_temp_roll_mean_{window}'] = df['AMBIENT_TEMPERATURE'].shift(1).rolling(window).mean()
    df[f'amb_temp_roll_std_{window}']  = df['AMBIENT_TEMPERATURE'].shift(1).rolling(window).std()

# Drop rows with NaN from rolling
df = df.dropna().reset_index(drop=True)

# Summary 
# Exclude module temperature — it's a consequence of power output, not a cause
feature_cols = [c for c in df.columns
                if c not in ['DATE_TIME', 'DC_POWER', 'PLANT_ID',
                             'SOURCE_KEY', 'MODULE_TEMPERATURE']]

print(f"Total features: {len(feature_cols)}")
print("Features:", feature_cols)
print("Dataset shape after dropping NaNs:", df.shape)

df.to_csv('features.csv', index=False)
print("\nSaved features.csv")