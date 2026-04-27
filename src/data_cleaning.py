import pandas as pd
import os

# Load dataset
df = pd.read_csv("data/train.csv")

print("Dataset Loaded Successfully!")
print("Original Shape:", df.shape)

# Check duplicate rows
print("Duplicate Rows:", df.duplicated().sum())

# Remove duplicate rows if any
df = df.drop_duplicates()

# Separate target column
target = "SalePrice"

# Remove columns with too many missing values
missing_percent = df.isnull().mean() * 100
columns_to_drop = missing_percent[missing_percent > 50].index

print("\nColumns dropped because more than 50% values are missing:")
print(list(columns_to_drop))

df = df.drop(columns=columns_to_drop)

# Fill missing values
for column in df.columns:
    if df[column].dtype == "object":
        df[column] = df[column].fillna(df[column].mode()[0])
    else:
        df[column] = df[column].fillna(df[column].median())

print("\nMissing values after cleaning:")
print(df.isnull().sum().sum())

print("Cleaned Shape:", df.shape)

# Save cleaned dataset
os.makedirs("data", exist_ok=True)
df.to_csv("data/cleaned_train.csv", index=False)

print("\nCleaned dataset saved as: data/cleaned_train.csv")