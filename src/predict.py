import pandas as pd
import joblib

# Load model
model = joblib.load("models/best_house_price_model.pkl")

# Load dataset to get structure
df = pd.read_csv("data/cleaned_train.csv")

# Create empty sample
sample = df.drop("SalePrice", axis=1).iloc[0].copy()

print("Enter house details:")

# Example inputs (you can change later)
sample["GrLivArea"] = float(input("Living Area (e.g. 1500): "))
sample["OverallQual"] = int(input("Overall Quality (1-10): "))

# Convert to DataFrame
sample_df = pd.DataFrame([sample])

# Predict
prediction = model.predict(sample_df)

print("\nEstimated House Price:")
print("$", round(prediction[0], 2))