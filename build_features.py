import pandas as pd
import numpy as np
import pvlib

# Load data
gen = pd.read_csv('Plant_1_Generation_Data.csv')
weather = pd.read_csv('Plant_1_Weather_Sensor_Data.csv')

# Parse timestamps
gen['DATE_TIME'] = pd.to_datetime(gen['DATE_TIME'], dayfirst=True)
weather['DATE_TIME'] = pd.to_datetime(weather['DATE_TIME'], dayfirst=True)

# Merge on timestamp
df = pd.merge(weather, gen[['DATE_TIME', 'DC_POWER']].groupby('DATE_TIME').sum().reset_index(), on='DATE_TIME')
df = df.sort_values('DATE_TIME').reset_index(drop=True)

print("Merged shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

df.to_csv('merged.csv', index=False)
print("\nSaved merged.csv")