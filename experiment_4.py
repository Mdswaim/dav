# Feature Engineering: Normalization, Standardization and PCA
# Dataset: car_performance.csv

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

# Step 2: Load dataset
df = pd.read_csv("car_performance.csv")

print("Original Dataset:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# Step 3: Select numerical columns
numeric_data = df.select_dtypes(include=np.number)

# Remove columns containing only missing values
numeric_data = numeric_data.dropna(axis=1, how='all')

print("\nNumerical Data:")
print(numeric_data.head())

# Step 4: Handle missing values
imputer = SimpleImputer(strategy='median')
clean_data = imputer.fit_transform(numeric_data)

clean_df = pd.DataFrame(
    clean_data, columns=numeric_data.columns
)

# Step 5: Normalization
normalizer = MinMaxScaler()
normalized_data = normalizer.fit_transform(clean_df)

normalized_df = pd.DataFrame(
    normalized_data, columns=clean_df.columns
)

print("\nNormalized Data:")
print(normalized_df.head())

# Plot Normalization
plt.figure(figsize=(10, 5))

for column in normalized_df.columns:
    plt.plot(normalized_df.index[:50],
             normalized_df[column][:50],
             label=column)

plt.title("Normalization of Car Performance Data")
plt.xlabel("Data Index")
plt.ylabel("Normalized Values")
plt.legend()
plt.grid()
plt.show()

# Step 6: Standardization
scaler = StandardScaler()
standardized_data = scaler.fit_transform(clean_df)

standardized_df = pd.DataFrame(
    standardized_data, columns=clean_df.columns
)

print("\nStandardized Data:")
print(standardized_df.head())

# Plot Standardization
plt.figure(figsize=(10, 5))

for column in standardized_df.columns:
    plt.plot(standardized_df.index[:50],
             standardized_df[column][:50],
             label=column)

plt.title("Standardization of Car Performance Data")
plt.xlabel("Data Index")
plt.ylabel("Standardized Values")
plt.legend()
plt.grid()
plt.show()

# Step 7: Principal Component Analysis (PCA)
if standardized_data.shape[1] < 2:
    raise ValueError("PCA requires at least two numerical features.")

pca = PCA(n_components=2)
pca_data = pca.fit_transform(standardized_data)

pca_df = pd.DataFrame(
    pca_data, columns=['PC1', 'PC2']
)

print("\nPCA Reduced Data:")
print(pca_df.head())

# Plot PCA
plt.figure(figsize=(8, 5))

plt.scatter(pca_df['PC1'], pca_df['PC2'])

plt.title("PCA - Car Performance Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid()
plt.show()

# Step 8: Explained Variance
plt.figure(figsize=(7, 5))

plt.bar(['PC1', 'PC2'], pca.explained_variance_ratio_)

plt.title("PCA Explained Variance")
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.show()

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(sum(pca.explained_variance_ratio_))

print("\nFeature Engineering Completed Successfully!")
