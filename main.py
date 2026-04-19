import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import joblib
import os

# Create fake machine data
np.random.seed(42)

data = pd.DataFrame({
    'temperature': np.random.normal(70, 10, 100),
    'vibration': np.random.normal(30, 5, 100),
    'pressure': np.random.normal(100, 15, 100),
})

# Create failure condition
data['failure'] = ((data['temperature'] > 80) & (data['vibration'] > 35)).astype(int)

# --- DATA INSPECTION (The "Pro" Step) ---
print("Data Statistics:")
print(data.describe())
print("\nFailure Counts (0=Healthy, 1=Failed):")
print(data['failure'].value_counts())

# Split features and target
X = data[['temperature', 'vibration', 'pressure']]
y = data['failure']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)

# Note: 1.0 accuracy is due to the clean, synthetic nature of the rules applied

# Visualization
plt.scatter(data['temperature'], data['vibration'], c=data['failure'])
plt.xlabel('Temperature')
plt.ylabel('Vibration')
plt.title('Failure Detection Visualization')
plt.show()


# Create a folder for models if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

# Save the brain
model_path = 'models/maintenance_model.pkl'
joblib.dump(model, model_path)

print(f"--- SUCCESS: Model saved to {model_path} ---")
