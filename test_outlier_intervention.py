
import pandas as pd
import numpy as np

from src.optimization.intervention_engine import InterventionEngine

# ==========================================
# CREATE TEST DATASET
# ==========================================

np.random.seed(42)

df = pd.DataFrame({
    "Age": np.random.normal(35, 8, 100),
    "Salary": np.random.normal(40000, 10000, 100),
    "Experience": np.random.normal(8, 3, 100)
})

# Introduce extreme outliers
df.loc[95, "Age"] = 120
df.loc[96, "Salary"] = 500000
df.loc[97, "Experience"] = 40

# Create target variable
df["Purchased"] = (
    (df["Age"] > 35) | (df["Salary"] > 45000)
).astype(int)

# ==========================================
# INITIALIZE INTERVENTION ENGINE
# ==========================================

engine = InterventionEngine(
    dataframe=df,
    target_column="Purchased",
    task_type="classification"
)

# ==========================================
# EVALUATE OUTLIER INTERVENTION
# ==========================================

result = engine.evaluate_outlier_interventions()

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== OUTLIER INTERVENTION RESULTS ==========")

print("\nIntervention Comparison:")
print(result["results"].to_string(index=False))

print("\nBaseline CV Score:", result["baseline_cv_score"])

print("Treated CV Score:", result["treated_cv_score"])

print("Baseline Test Score:", result["baseline_test_score"])

print("Treated Test Score:", result["treated_test_score"])

print("Test Improvement:", result["test_improvement"])

print("Metric:", result["metric_name"])

print("Intervention Improved:", result["intervention_improved"])
