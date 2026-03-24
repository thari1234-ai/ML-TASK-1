import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load Data
df = pd.read_csv("data/life_expectancy.csv")

print("First 5 rows:\n", df.head())

# 2. Explore
print("\nMissing values:\n", df.isnull().sum())
print("\nStatistics:\n", df.describe())

# Fill missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# 3. Prepare Data
features = ["Adult Mortality", "Alcohol", "GDP", "Schooling", "HIV/AIDS"]
target = "Life expectancy"

X = df[features]
y = df[target]

# Scatter plots
for col in features:
    plt.scatter(df[col], y)
    plt.xlabel(col)
    plt.ylabel("Life Expectancy")
    plt.title(f"{col} vs Life Expectancy")
    plt.show()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Build Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMSE:", mse)
print("R2 Score:", r2)

# 6. Interpret
coeff = pd.DataFrame(model.coef_, X.columns, columns=["Coefficient"])
print("\nFeature Importance:\n", coeff)

# Plot Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Life Expectancy Prediction")
plt.show()