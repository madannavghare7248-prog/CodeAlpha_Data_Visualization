import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create output folder if it doesn't exist
os.makedirs("output", exist_ok=True)

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Set graph style
sns.set(style="whitegrid")

# 1. Survival Count
plt.figure(figsize=(6,5))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Number of Passengers")
plt.savefig("output/survival_count.png")
plt.show()

# 2. Survival by Gender
plt.figure(figsize=(6,5))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.savefig("output/survival_by_gender.png")
plt.show()

# 3. Passenger Class Distribution
plt.figure(figsize=(6,5))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class Distribution")
plt.savefig("output/passenger_class.png")
plt.show()

# 4. Age Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("output/age_distribution.png")
plt.show()

# 5. Fare Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.savefig("output/fare_distribution.png")
plt.show()

# 6. Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues")
plt.title("Correlation Heatmap")
plt.savefig("output/correlation_heatmap.png")
plt.show()

# 7. Survival by Embarked Port
plt.figure(figsize=(6,5))
sns.countplot(x="Embarked", hue="Survived", data=df)
plt.title("Survival by Embarked Port")
plt.savefig("output/survival_by_embarked.png")
plt.show()

print("Data Visualization Project Completed Successfully!")