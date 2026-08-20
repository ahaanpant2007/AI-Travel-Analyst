import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv('cleaned_flight_data.csv')

features = ['Airline', 'Source', 'Destination', 'Travel_Class', 'Season', 
            'Weekday', 'Aircraft_Type', 'Booking_Channel', 'Distance_km', 
            'Days_Before_Departure', 'Passenger_Count', 'Total_Stops', 'Duration_hours']

X = pd.get_dummies(df[features], drop_first=True)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model Training Complete!")
print(f"Mean Absolute Error (MAE): INR {mae:.2f}")
print(f"R2 Score: {r2:.4f}")

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 5))
importances.plot(kind='barh', color='steelblue').invert_yaxis()
plt.title('Top 10 Factors Driving Flight Prices')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('chart6_feature_importance.png')
plt.close()

print("Feature importance chart saved as chart6_feature_importance.png")