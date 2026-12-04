import pandas as pd
import numpy as np

# Step 1: Load the dataset
df = pd.read_csv("AirQualityUCI.csv", sep=";", decimal=",")

print("Original Dataset:")
print(df.head())

# Step 2: Select numerical columns
numeric_cols = df.select_dtypes(include=np.number).columns

# Remove columns that contain only missing values
numeric_cols = [
    col for col in numeric_cols
    if df[col].notna().any()
]

# Step 3: Handle missing values
df[numeric_cols] = df[numeric_cols].replace(-200, np.nan)

# Step 4: Detect and treat outliers using IQR
df_treated = df.copy()

for col in numeric_cols:

    # Calculate Q1 and Q3
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    # Calculate IQR
    IQR = Q3 - Q1

    # Calculate lower and upper limits
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Identify outliers
    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]

    print("\nColumn:", col)
    print("Lower Limit:", lower_limit)
    print("Upper Limit:", upper_limit)
    print("Number of Outliers:", len(outliers))

    # Treat outliers using capping
    df_treated[col] = df[col].clip(
        lower=lower_limit,
        upper=upper_limit
    )

# Step 5: Display treated dataset
print("\nDataset After IQR Treatment:")
print(df_treated.head())

# Step 6: Save the treated dataset
df_treated.to_csv("AirQuality_IQR_Treated.csv", index=False)

print("\nTreated dataset saved successfully.")
