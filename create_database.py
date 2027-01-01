import pandas as pd
import sqlite3

# Load prepared dataset
df = pd.read_csv("data/hotels_prepared.csv")

# Create database connection
connection = sqlite3.connect("data/hotel.db")

# Import data into a database table
df.to_sql(
    "bookings",
    connection,
    if_exists="replace",
    index=False
)

connection.close()

print("Database created successfully!")
