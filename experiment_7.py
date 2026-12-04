import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("World Economic Indicators - Sheet1.csv")

# Select required columns and remove missing values
df = df[['GDP per capita',
         'Individuals using the Internet',
         'Unemployment',
         'Life expectancy at birth']].dropna()

print("Dataset Loaded Successfully")
print(df.head())


# =====================================
# 1. SIMPLE LINEAR REGRESSION
# =====================================

print("\nSIMPLE LINEAR REGRESSION")

# Independent and dependent variables
X1 = df[['GDP per capita']]
y1 = df['Life expectancy at birth']

# Split data
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42
)

# Create and train model
model1 = LinearRegression()
model1.fit(X1_train, y1_train)

# Prediction
pred1 = model1.predict(X1_test)

# Evaluation
print("Slope:", model1.coef_[0])
print("Intercept:", model1.intercept_)
print("MSE:", mean_squared_error(y1_test, pred1))
print("RMSE:", mean_squared_error(y1_test, pred1) ** 0.5)
print("R2 Score:", r2_score(y1_test, pred1))

# Plot graph
plt.scatter(X1_test, y1_test, color='blue')
plt.plot(X1_test, pred1, color='red')
plt.xlabel("GDP per Capita")
plt.ylabel("Life Expectancy")
plt.title("Simple Linear Regression")
plt.show()


# =====================================
# 2. MULTIPLE LINEAR REGRESSION
# =====================================

print("\nMULTIPLE LINEAR REGRESSION")

# Independent and dependent variables
X2 = df[['GDP per capita',
         'Individuals using the Internet',
         'Unemployment']]

y2 = df['Life expectancy at birth']

# Split data
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

# Create and train model
model2 = LinearRegression()
model2.fit(X2_train, y2_train)

# Prediction
pred2 = model2.predict(X2_test)

# Evaluation
print("Coefficients:", model2.coef_)
print("Intercept:", model2.intercept_)
print("MSE:", mean_squared_error(y2_test, pred2))
print("RMSE:", mean_squared_error(y2_test, pred2) ** 0.5)
print("R2 Score:", r2_score(y2_test, pred2))

# Plot graph
plt.scatter(y2_test, pred2, color='blue')
plt.xlabel("Actual Life Expectancy")
plt.ylabel("Predicted Life Expectancy")
plt.title("Multiple Linear Regression")
plt.show()


# =====================================
# 3. CHECKING MODEL ASSUMPTIONS
# =====================================

residuals = y2_test - pred2

plt.scatter(pred2, residuals, color='green')
plt.axhline(y=0, color='red')
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()


# =====================================
# FINAL RESULT
# =====================================

print("\nBOTH MODELS EXECUTED SUCCESSFULLY")
