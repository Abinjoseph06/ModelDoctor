import pandas as pd
import numpy as np

from src.models.training_engine import MLTrainingEngine

# ==========================================
# 1. CLASSIFICATION TEST
# ==========================================

print("\n========== AUTOMATIC CLASSIFICATION TEST ==========")

np.random.seed(42)

classification_data = pd.DataFrame({
    "Age": np.random.randint(20, 70, 150),
    "Cholesterol": np.random.randint(150, 300, 150),
    "BloodPressure": np.random.randint(80, 180, 150),
    "BMI": np.random.uniform(18, 40, 150)
})

classification_data["Disease"] = (
    (classification_data["Age"] > 45).astype(int)
)

classification_engine = MLTrainingEngine(
    classification_data,
    target_column="Disease",
    task_type="auto"
)

classification_results = classification_engine.train_models()

print("Detected Task:", classification_results["task_type"])
print("Best Algorithm:", classification_results["best_model_name"])

print("\nAlgorithm Rankings:")
print(classification_results["results"].to_string(index=False))


# ==========================================
# 2. REGRESSION TEST
# ==========================================

print("\n========== AUTOMATIC REGRESSION TEST ==========")

regression_data = pd.DataFrame({
    "Area": np.random.randint(500, 3000, 150),
    "Bedrooms": np.random.randint(1, 6, 150),
    "Age": np.random.randint(1, 40, 150)
})

regression_data["Price"] = (
    regression_data["Area"] * 150
    + regression_data["Bedrooms"] * 10000
    - regression_data["Age"] * 2000
    + np.random.normal(0, 15000, 150)
)

regression_engine = MLTrainingEngine(
    regression_data,
    target_column="Price",
    task_type="auto"
)

regression_results = regression_engine.train_models()

print("Detected Task:", regression_results["task_type"])
print("Best Algorithm:", regression_results["best_model_name"])

print("\nAlgorithm Rankings:")
print(regression_results["results"].to_string(index=False))