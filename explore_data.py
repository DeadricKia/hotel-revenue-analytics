import pandas as pd
import pandas as pd

# 1. Load dataset
df = pd.read_csv("data/hotels.csv")


# 2. Dataset overview
print("\n--- Dataset Overview ---")
print(df.head())
print("Dataset dimensions:", df.shape)

print("\nReservations by hotel:")
print(df["hotel"].value_counts())


# 3. Cancellation analysis
print("\n--- Cancellation Analysis ---")
print(df["is_canceled"].value_counts())

cancellation_rate = df["is_canceled"].mean() * 100
print(f"Overall cancellation rate: {cancellation_rate:.2f}%")


# 4. Hotel comparison
print("\n--- Hotel Comparison ---")

hotel_cancellation = df.groupby("hotel")["is_canceled"].mean() * 100
print(hotel_cancellation.round(2))

hotel_lead_time = df.groupby("hotel")["lead_time"].mean()
print(hotel_lead_time.round(2))


# 5. Lead time analysis
print("\n--- Lead Time Analysis ---")

lead_time_analysis = df.groupby(
    ["hotel", "is_canceled"]
)["lead_time"].mean()

print(lead_time_analysis.round(2))


# 6. Short lead time cancellation rate
short_lead = df[df["lead_time"] <= 30]

short_cancellation = short_lead["is_canceled"].mean() * 100

print(f"Short lead time cancellation rate: {short_cancellation:.2f}%")
# 7. Long lead time cancellation rate
long_lead = df[df["lead_time"] > 30]

long_cancellation = long_lead["is_canceled"].mean() * 100

print(f"Long lead time cancellation rate: {long_cancellation:.2f}%")


# 8. Sample sizes
print(f"Short lead time bookings: {len(short_lead):,}")
print(f"Long lead time bookings: {len(long_lead):,}")

# 9. Data quality assessment
print("\n--- Data Quality Assessment ---")

missing_values = df.isna().sum()

print(missing_values)

# 10. Data cleaning
print("\n--- Data Cleaning ---")

df_clean = df.copy()

df_clean["has_agent"] = df_clean["agent"].notna().astype(int)

df_clean["has_company"] = df_clean["company"].notna().astype(int)

df_clean["children_missing"] = df_clean["children"].isna().astype(int)

df_clean["country"] = df_clean["country"].fillna("Unknown")

print(df_clean["country"].isna().sum())

missing_children = df_clean.loc[
    df_clean["children"].isna(),
    ["hotel", "adults", "children", "babies"]
]

print(missing_children)

print(df_clean["has_agent"].value_counts())
print(df_clean["has_company"].value_counts())

# 11. Statistical analysis
print("\n--- Statistical Analysis ---")

statistics = df_clean[
    ["lead_time", "adr", "adults", "children", "babies"]
].describe()

print(statistics.round(2))

# 12. Outlier investigation
print("\n--- Outlier Investigation ---")

unusual_rates = df_clean.loc[
    (df_clean["adr"] < 0) | (df_clean["adr"] > 1000),
    ["hotel", "adr", "adults", "market_segment", "is_canceled"]
]

print(unusual_rates)

df_clean["adr_review_required"] = (
    (df_clean["adr"] < 0) | (df_clean["adr"] > 1000)
).astype(int)

# 13. Guest count validation

df_clean["total_guests"] = (
    df_clean["adults"]
    + df_clean["children"]
    + df_clean["babies"]
)

zero_guests = df_clean[df_clean["total_guests"] == 0]

print("\n--- Guest Count Validation ---")
print("Reservations with zero guests:", len(zero_guests))

print(zero_guests[
    ["hotel", "total_guests", "adr", "is_canceled"]
].head(10))

df_clean["zero_guests_flag"] = (
    df_clean["total_guests"] == 0
).astype(int)

# 14. Length of stay analysis

df_clean["total_nights"] = (
    df_clean["stays_in_week_nights"]
    + df_clean["stays_in_weekend_nights"]
)

print("\n--- Length of Stay Analysis ---")
print(df_clean["total_nights"].describe().round(2))

print("Zero-night bookings:", len(
    df_clean[df_clean["total_nights"] == 0]
))

# 15. Save prepared dataset

df_clean["zero_nights_flag"] = (
    df_clean["total_nights"] == 0
).astype(int)

df_clean.to_csv("data/hotels_prepared.csv", index=False)

print("\n--- Data Preparation Complete ---")
print("Original dataset:", df.shape)
print("Prepared dataset:", df_clean.shape)
print("Rows preserved:", len(df_clean) == len(df))