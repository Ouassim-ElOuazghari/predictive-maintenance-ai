import joblib
import pandas as pd

# 1. Load the "saved brain"
model = joblib.load('models/maintenance_model.pkl')

# 2. Simulate new sensor data (Imagine a machine on your factory floor)
# Let's test a machine that is overheating and shaking
new_machine = pd.DataFrame({
    'temperature': [85],
    'vibration': [40],
    'pressure': [110]
})

# 3. Ask the AI for its opinion
prediction = model.predict(new_machine)
result = "DANGER: Failure Likely" if prediction[0] == 1 else "Status: Healthy"

print(f"--- Sensor Analysis ---")
print(new_machine)
print(f"Prediction: {result}")
