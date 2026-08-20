import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('cleaned_flight_data.csv')

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='Travel_Class', y='Price', palette='Set2')
plt.title('Flight Price Distribution by Travel Class')
plt.xlabel('Travel Class')
plt.ylabel('Price (INR)')
plt.tight_layout()
plt.savefig('chart1_price_by_class.png')
plt.close()

plt.figure(figsize=(10, 5))
days_price = df.groupby('Days_Before_Departure')['Price'].mean().reset_index()
sns.lineplot(data=days_price, x='Days_Before_Departure', y='Price', color='teal', linewidth=2)
plt.title('Average Price vs Days Before Departure')
plt.xlabel('Days Before Departure')
plt.ylabel('Average Price (INR)')
plt.tight_layout()
plt.savefig('chart2_price_vs_lead_time.png')
plt.close()

plt.figure(figsize=(10, 5))
airline_order = df.groupby('Airline')['Price'].mean().sort_values(ascending=False).index
sns.barplot(data=df, x='Airline', y='Price', order=airline_order, ci=None, palette='viridis')
plt.xticks(rotation=45)
plt.title('Average Flight Price by Airline')
plt.xlabel('Airline')
plt.ylabel('Average Price (INR)')
plt.tight_layout()
plt.savefig('chart3_price_by_airline.png')
plt.close()

plt.figure(figsize=(8, 6))
numeric_cols = ['Distance_km', 'Duration_hours', 'Days_Before_Departure', 'Total_Stops', 'Passenger_Count', 'Price']
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix of Numerical Features')
plt.tight_layout()
plt.savefig('chart4_correlation_heatmap.png')
plt.close()

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x='Total_Stops', y='Price', ci=None, palette='magma')
plt.title('Average Flight Price vs Number of Stops')
plt.xlabel('Total Stops')
plt.ylabel('Average Price (INR)')
plt.tight_layout()
plt.savefig('chart5_price_vs_stops.png')
plt.close()

print("All 5 chart images generated and saved successfully!")