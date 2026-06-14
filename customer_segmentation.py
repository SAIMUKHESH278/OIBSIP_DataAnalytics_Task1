# ======================================
# Customer Segmentation Analysis
# Part 1: Import, Load and Clean Data
# ======================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# --------------------------------------
# 1. Load Dataset
# --------------------------------------

df = pd.read_csv("ifood_df.csv")

print("Dataset Loaded Successfully!")

print("\nFirst 5 Rows:")
print(df.head())


# --------------------------------------
# 2. Dataset Information
# --------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())


# --------------------------------------
# 3. Check Missing Values
# --------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())


# --------------------------------------
# 4. Remove Duplicates
# --------------------------------------

print("\nDuplicate Rows:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Duplicates Removed Successfully!")


# --------------------------------------
# 5. Handle Missing Values
# --------------------------------------

numeric_columns = df.select_dtypes(include=np.number).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

print("\nMissing Values Handled!")


# --------------------------------------
# 6. Statistical Summary
# --------------------------------------

print("\nStatistical Summary:")
print(df.describe())
# ======================================
# Part 2: Data Visualization & Analysis
# ======================================


# --------------------------------------
# 7. Age Distribution
# --------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(df["Age"], bins=30, kde=True)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.show()


# --------------------------------------
# 8. Income Distribution
# --------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(df["Income"], bins=30, kde=True)

plt.title("Customer Income Distribution")
plt.xlabel("Income")
plt.ylabel("Number of Customers")

plt.show()


# --------------------------------------
# 9. Total Spending Distribution
# --------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(df["MntTotal"], bins=30, kde=True)

plt.title("Customer Total Spending Distribution")
plt.xlabel("Total Spending")
plt.ylabel("Number of Customers")

plt.show()


# --------------------------------------
# 10. Income vs Spending
# --------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x="Income",
    y="MntTotal",
    data=df
)

plt.title("Income vs Total Spending")
plt.xlabel("Income")
plt.ylabel("Total Spending")

plt.show()


# --------------------------------------
# 11. Correlation Heatmap
# --------------------------------------

plt.figure(figsize=(14, 10))

numeric_data = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_data.corr(),
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()


# --------------------------------------
# 12. Customer Purchase Analysis
# --------------------------------------

purchase_columns = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

total_purchase = df[purchase_columns].mean()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=total_purchase.index,
    y=total_purchase.values
)

plt.title("Average Spending by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Average Amount Spent")

plt.xticks(rotation=45)

plt.show()
# ======================================
# Part 3: K-Means Clustering & Segmentation
# ======================================


# --------------------------------------
# 13. Select Features for Clustering
# --------------------------------------

features = df[
    [
        "Age",
        "Income",
        "MntTotal",
        "NumWebPurchases",
        "NumStorePurchases",
        "NumCatalogPurchases",
        "NumWebVisitsMonth"
    ]
]


# --------------------------------------
# 14. Feature Scaling
# --------------------------------------

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

print("\nFeatures Scaled Successfully!")


# --------------------------------------
# 15. Elbow Method to Find Best Clusters
# --------------------------------------

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(scaled_features)

    wcss.append(kmeans.inertia_)


plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o"
)

plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()


# --------------------------------------
# 16. Apply K-Means Clustering
# --------------------------------------

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Customer_Segment"] = kmeans.fit_predict(scaled_features)


print("\nCustomer Segments Created Successfully!")

print("\nCustomers in Each Segment:")
print(df["Customer_Segment"].value_counts())


# --------------------------------------
# 17. Customer Segment Visualization
# --------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x="Income",
    y="MntTotal",
    hue="Customer_Segment",
    data=df,
    palette="Set1",
    s=80
)

plt.title("Customer Segments Based on Income and Spending")
plt.xlabel("Income")
plt.ylabel("Total Spending")

plt.legend(title="Segment")

plt.show()


# --------------------------------------
# 18. Segment Summary
# --------------------------------------

print("\nCustomer Segment Summary:")

summary = df.groupby("Customer_Segment")[
    [
        "Age",
        "Income",
        "MntTotal",
        "NumWebPurchases",
        "NumStorePurchases",
        "NumCatalogPurchases"
    ]
].mean()

print(summary)


# --------------------------------------
# 19. Business Insights
# --------------------------------------

print("\nBusiness Insights:")

print("""
Segment 0: Potential customers with unique purchasing behavior.
Segment 1: High-value customers with higher income and spending.
Segment 2: Customers with moderate income and moderate purchases.
Segment 3: Customers requiring targeted marketing strategies.
""")


# --------------------------------------
# 20. Final Message
# --------------------------------------

print("\nCustomer Segmentation Analysis Project Completed Successfully!")