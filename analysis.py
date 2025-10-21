import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# ------------------ Load dataset ------------------
df = pd.read_csv("heart.csv")

# ------------------ Data Preprocessing ------------------
# Identify categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns

# Convert categorical columns to numeric using get_dummies
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# ------------------ Features & Target ------------------
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# ------------------ Train-Test Split ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------ Train Random Forest ------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ------------------ Predictions & Evaluation ------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ------------------ Save Model & Columns ------------------
# Save model
with open("random_forest_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save feature columns for future predictions
with open("model_columns.pkl", "wb") as file:
    pickle.dump(X.columns.tolist(), file)

print("\nTrained model saved as 'random_forest_model.pkl'")
print("Feature columns saved as 'model_columns.pkl'")
