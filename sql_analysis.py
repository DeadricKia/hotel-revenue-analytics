import sqlite3
import pandas as pd

connection = sqlite3.connect("data/hotel.db")

query = """
SELECT COUNT(*) AS total_bookings
FROM bookings;
"""
query = """
      WITH hotel_benchmark AS (
    SELECT
        hotel,
        AVG(is_canceled) * 100 AS benchmark_rate
    FROM bookings
    GROUP BY hotel
)

SELECT
    b.hotel,
    b.market_segment,
    COUNT(*) AS total_bookings,
    ROUND(AVG(b.is_canceled) * 100, 2) AS cancellation_rate,
    ROUND(h.benchmark_rate, 2) AS benchmark,
    ROUND(AVG(b.is_canceled) * 100 - h.benchmark_rate, 2) AS difference_pp

FROM bookings AS b
JOIN hotel_benchmark AS h
    ON b.hotel = h.hotel

GROUP BY b.hotel, b.market_segment, h.benchmark_rate
HAVING COUNT(*) >= 1000
ORDER BY b.hotel, difference_pp DESC;
"""
result = pd.read_sql_query(query, connection)

print(result)

connection.close()
