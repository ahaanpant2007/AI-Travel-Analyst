import pandas as pd
import numpy as np
import re

def clean_flight_data(file_path):
    df = pd.read_csv(file_path)

    for col in ['Price', 'Distance_km', 'Days_Before_Departure']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['Price']).reset_index(drop=True)

    word_to_num = {
        'one': 1, 'two': 2, 'three': 3, 'four': 4,
        'five': 5, 'six': 6, 'seven': 7, 'eight': 8
    }

    def parse_passengers(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip().lower()
        if val_str in word_to_num:
            return word_to_num[val_str]
        try:
            return float(val_str)
        except ValueError:
            return np.nan

    df['Passenger_Count'] = df['Passenger_Count'].apply(parse_passengers)

    stops_map = {
        'non-stop': 0, 'non stop': 0, '0': 0, '0 stops': 0,
        '1 stop': 1, '1': 1,
        '2 stops': 2, '2': 2,
        '3 stops': 3, '3': 3
    }
    df['Total_Stops'] = df['Total_Stops'].astype(str).str.lower().str.strip().map(stops_map)

    def parse_duration(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip()
        try:
            return float(val_str)
        except ValueError:
            hours = re.search(r'(\d+)\s*h', val_str)
            mins = re.search(r'(\d+)\s*m', val_str)
            h = float(hours.group(1)) if hours else 0.0
            m = float(mins.group(1)) if mins else 0.0
            total = h + (m / 60.0)
            return total if total > 0 else np.nan

    df['Duration_hours'] = df['Duration'].apply(parse_duration)

    city_map = {
        'HYD': 'Hyderabad', 'BOM': 'Mumbai', 'PNQ': 'Pune', 'DXB': 'Dubai',
        'Bangalore Airport': 'Bangalore', 'Jaipur Airport': 'Jaipur',
        'Singapore Airport': 'Singapore', 'DEL': 'Delhi', 'CCU': 'Kolkata',
        'MAA': 'Chennai', 'BLR': 'Bangalore'
    }
    df['Source'] = df['Source'].replace(city_map)
    df['Destination'] = df['Destination'].replace(city_map)

    airline_map = {
        'AIR INDIA': 'Air India',
        'AIRASIA INDIA': 'AirAsia India',
        'INDIGO': 'Indigo'
    }
    df['Airline'] = df['Airline'].replace(airline_map)

    cat_cols = ['Airline', 'Source', 'Destination', 'Travel_Class', 
                'Season', 'Weekday', 'Aircraft_Type', 'Booking_Channel']
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    num_cols = ['Distance_km', 'Days_Before_Departure', 
                'Passenger_Count', 'Duration_hours', 'Total_Stops']
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    df = df.drop(columns=['Duration'])

    return df

df_cleaned = clean_flight_data('flight_pricing_dataset.csv')
print(df_cleaned.head())
df_cleaned = clean_flight_data('flight_pricing_dataset.csv')
df_cleaned.to_csv('cleaned_flight_data.csv', index=False)
print("Cleaned data saved to cleaned_flight_data.csv")