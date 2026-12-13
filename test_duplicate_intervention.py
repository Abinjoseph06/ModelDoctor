
import pandas as pd
import numpy as np

from src.optimization.intervention_engine import InterventionEngine

# ==========================================
# CREATE TEST DATASET
# ==========================================

np.random.seed(42)

df = pd.DataFrame({
    "Age": np.random.randint(20, 60, 100),
    "Salary": np.random.randint(20000, 90000, 100),
    "Experience": np.random.randint(1, 30, 100)
})

df["Purchased"] = (
    (df["Age"] > 35) | (df["Salary"] > 50000)
).astype(int)

# Introduce exact duplicate records
duplicates = df.iloc[:20].copy()

df = pd.concat(
    [df, duplicates],
    ignore_index=True
)

print("Original Dataset Rows:", len(df))
print("Exact Duplicate Records:", df.duplicated().sum())

# ==========================================
# INITIALIZE ENGINE
# ==========================================

engine = InterventionEngine(
    dataframe=df,
    target_column="Purchased",
    task_type="classification"
)

# ==========================================
# EVALUATE DUPLICATE INTERVENTION
# ==========================================

result = engine.evaluate_duplicate_intervention()

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== DUPLICATE INTERVENTION RESULTS ==========")

print("Original Training Rows:", result["original_training_rows"])
print("Cleaned Training Rows:", result["cleaned_training_rows"])
print("Removed Duplicates:", result["removed_duplicates"])

print("\nBaseline CV Score:", result["baseline_cv_score"])
print("Treated CV Score:", result["treated_cv_score"])
print("CV Improvement:", result["cv_improvement"])

print("\nBaseline Test F1:", result["baseline_test_score"])
print("Treated Test F1:", result["treated_test_score"])
print("Test Improvement:", result["test_improvement"])

print("\nIntervention Improved:", result["intervention_improved"])
