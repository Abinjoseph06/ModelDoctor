import pandas as pd
import numpy as np

from src.optimization.intervention_engine import InterventionEngine


np.random.seed(42)

# Generate sample dataset
rows = 200

df = pd.DataFrame({
    "Age": np.random.randint(20, 60, rows),
    "Salary": np.random.randint(20000, 100000, rows),
    "Experience": np.random.randint(1, 30, rows),
    "Constant_Feature": 100
})

# Generate target
df["Purchased"] = (
    (df["Age"] > 35) &
    (df["Salary"] > 50000)
).astype(int)

print("Original Dataset Shape:", df.shape)

print(
    "Constant Features:",
    df.drop(columns=["Purchased"])
      .columns[
          df.drop(columns=["Purchased"])
          .nunique(dropna=True) <= 1
      ].tolist()
)

# Initialize intervention engine
engine = InterventionEngine(
    dataframe=df,
    target_column="Purchased",
    task_type="classification"
)

# Evaluate intervention
results = engine.evaluate_constant_feature_intervention()

print("\n========== CONSTANT FEATURE INTERVENTION ==========")

print("Detected Constant Features:")
print(results["constant_features"])

print("\nOriginal Feature Count:")
print(results["original_feature_count"])

print("\nRemaining Feature Count:")
print(results["remaining_feature_count"])

print("\nBaseline CV Score:")
print(results["baseline_cv_score"])

print("\nTreated CV Score:")
print(results["treated_cv_score"])

print("\nCV Improvement:")
print(results["cv_improvement"])

print("\nBaseline Test Metrics:")
print(results["baseline_test_metrics"])

print("\nTreated Test Metrics:")
print(results["treated_test_metrics"])

print("\nTest Improvement:")
print(results["test_improvement"])

print("\nIntervention Improved:")
print(results["intervention_improved"])