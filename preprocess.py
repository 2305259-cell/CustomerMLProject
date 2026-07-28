# ============================================
# Customer Purchase Prediction Project
# File: preprocess.py
# ============================================

# Import Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ============================================
# Load Dataset
# ============================================

data = pd.read_csv("dataset/online_shoppers_intention.csv")

# ============================================
# Basic Information
# ============================================

print("\nFirst 5 Rows")
print(data.head())

print("\nDataset Shape")
print(data.shape)

print("\nColumn Names")
print(data.columns)

print("\nMissing Values")
print(data.isnull().sum())

print("\nData Types")
print(data.dtypes)

# ============================================
# Find Categorical Columns
# ============================================

print("\nCategorical Columns")
print(data.select_dtypes(include="object").columns)

# ============================================
# Encode Text Columns
# ============================================

encoder = LabelEncoder()

# Convert Month into numbers
data["Month"] = encoder.fit_transform(data["Month"])

# Convert VisitorType into numbers
data["VisitorType"] = encoder.fit_transform(data["VisitorType"])

# ============================================
# Convert Boolean Columns
# ============================================

# Weekend: True -> 1 , False -> 0
data["Weekend"] = data["Weekend"].astype(int)

# Revenue: True -> 1 , False -> 0
data["Revenue"] = data["Revenue"].astype(int)

# ============================================
# Check Encoded Data
# ============================================

print("\nEncoded Dataset")
print(data.head())

print("\nNew Data Types")
print(data.dtypes)

# ============================================
# Separate Features and Target
# ============================================

X = data.drop("Revenue", axis=1)

y = data["Revenue"]

print("\nFeatures (X)")
print(X.head())

print("\nTarget (y)")
print(y.head())

# ============================================
# Save Clean Dataset
# ============================================

data.to_csv("dataset/cleaned_online_shoppers.csv", index=False)

print("\nCleaned dataset saved successfully!")

print("\nFile Name : cleaned_online_shoppers.csv")

print("\nPreprocessing Completed Successfully!")