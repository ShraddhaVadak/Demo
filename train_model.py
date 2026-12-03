import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv(r"C:\Users\SHRADDHA\Downloads\Student_Performance_Predictive_Analytics_Dataset.csv")

print("Columns:", data.columns)

# CHECK ORIGINAL VALUES
print("\nOriginal values:", data["Final_Result"].unique())

# CLEAN TARGET COLUMN

data["Final_Result"] = data["Final_Result"].astype(str).str.strip().str.lower()

# Correct mapping
mapping = {
    "pass": 1,
    "distinction": 1,
    "at_risk": 0
}

data["Final_Result"] = data["Final_Result"].map(mapping)

# Remove invalid rows
data = data.dropna(subset=["Final_Result"])

print("\nAfter cleaning:", data["Final_Result"].unique())
print("\nClass count:")
print(data["Final_Result"].value_counts())

# FEATURES & TARGET
y = data["Final_Result"]

if "Student_ID" in data.columns:
    X = data.drop(["Final_Result", "Student_ID"], axis=1)
else:
    X = data.drop("Final_Result", axis=1)

# Convert categorical → numeric
X = pd.get_dummies(X, drop_first=True)

# TRAIN MODEL
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save model + columns
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(X.columns, open("columns.pkl", "wb"))

print("\n Model trained and saved successfully!")