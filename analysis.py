import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv(r"C:\Users\SHRADDHA\Downloads\Student_Performance_Predictive_Analytics_Dataset.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())

# Encode categorical variables
le = LabelEncoder()

df['Sports_Participation'] = le.fit_transform(df['Sports_Participation'])
df['Club_Activity'] = le.fit_transform(df['Club_Activity'])
df['Final_Result'] = le.fit_transform(df['Final_Result'])

# Features and target
X = df.drop(['Student_ID', 'GPA', 'Final_Result'], axis=1)
y = df['Final_Result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# HYPERPARAMETER TUNING

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    verbose=2
)

# Train with tuning
grid_search.fit(X_train, y_train)

# Best model
model = grid_search.best_estimator_

print("\nBest Parameters:", grid_search.best_params_)

# MODEL TRAINING COMPLETE
print("\nModel Training Completed")

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Classification Report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()

for i in range(len(cm)):
    for j in range(len(cm[0])):
        plt.text(j, i, cm[i][j], ha='center', va='center')

plt.show()

# Feature Importance
importances = model.feature_importances_

plt.figure()
plt.bar(X.columns, importances)
plt.xticks(rotation=90)
plt.title("Feature Importance")
plt.show()