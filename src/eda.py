import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("data/cleaned_train.csv")

os.makedirs("plots", exist_ok=True)

print("EDA Started")
print("Dataset Shape:", df.shape)

# 1. SalePrice distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["SalePrice"], kde=True)
plt.title("Distribution of House Sale Prices")
plt.xlabel("Sale Price")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("plots/saleprice_distribution.png")
plt.close()

# 2. Correlation
numeric_df = df.select_dtypes(include=["int64", "float64"])
corr = numeric_df.corr()["SalePrice"].sort_values(ascending=False)

print("\nTop 10 features related to SalePrice:")
print(corr.head(10))

# 3. Top correlation bar chart
top_features = corr.head(10)

plt.figure(figsize=(10, 5))
top_features.plot(kind="bar")
plt.title("Top 10 Features Correlated with SalePrice")
plt.xlabel("Features")
plt.ylabel("Correlation")
plt.tight_layout()
plt.savefig("plots/top_features_correlation.png")
plt.close()

# 4. GrLivArea vs SalePrice
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df["GrLivArea"], y=df["SalePrice"])
plt.title("Living Area vs Sale Price")
plt.xlabel("Above Ground Living Area")
plt.ylabel("Sale Price")
plt.tight_layout()
plt.savefig("plots/grlivarea_vs_saleprice.png")
plt.close()

# 5. OverallQual vs SalePrice
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["OverallQual"], y=df["SalePrice"])
plt.title("Overall Quality vs Sale Price")
plt.xlabel("Overall Quality")
plt.ylabel("Sale Price")
plt.tight_layout()
plt.savefig("plots/overallqual_vs_saleprice.png")
plt.close()

print("\nEDA completed. All plots saved inside 'plots' folder.")