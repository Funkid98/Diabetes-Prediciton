# ============================
# 1. Imports
# ============================
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import joblib

# ============================
# 2. Load dataset
# ============================
diabetes_dataset = pd.read_csv('diabetes.csv')

# ============================
# 3. Separate features and target
# ============================
X = diabetes_dataset.drop(columns="Outcome", axis=1)
y = diabetes_dataset["Outcome"]

# ============================
# 4. Split data into train/test
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2
)

# ============================
# 5. Scale the features
# ============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================
# 6. Train SVM classifier
# ============================
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train_scaled, y_train)

# ============================
# 7. Evaluate model
# ============================
# Training accuracy
y_train_pred = classifier.predict(X_train_scaled)
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))

# Test accuracy
y_test_pred = classifier.predict(X_test_scaled)
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))

# ============================
# 8. Save the model and scaler
# ============================
joblib.dump(classifier, "svm_diabetes_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Model and scaler saved successfully!")
