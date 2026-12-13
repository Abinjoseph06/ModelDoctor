import pandas as pd

from src.optimization.intervention_engine import InterventionEngine

# Create a test dataset with missing values
df = pd.DataFrame({
    "Age": [22, 25, None, 30, 35, 40, None, 28, 32, 45,
            26, 38, 29, None, 42, 31, 36, 24, 39, 33],
    "Salary": [20000, 25000, 30000, None, 40000, 45000, 22000,
               28000, None, 50000, 26000, 42000, 29000, 35000,
               48000, None, 39000, 24000, 46000, 34000],
    "Experience": [1, 2, 3, 4, None, 8, 1, 3, 5, 10,
                   2, 7, 3, 6, 9, 4, None, 2, 8, 5],
    "Purchased": [
        0, 0, 0, 0, 1, 1, 0, 0, 1, 1,
        0, 1, 0, 1, 1, 0, 1, 0, 1, 1
    ]
})

# Initialize intervention engine
engine = InterventionEngine(
    dataframe=df,
    target_column="Purchased",
    task_type="classification"
)

# Evaluate interventions
result = engine.evaluate_missing_value_interventions()

print("\n========== INTERVENTION RESULTS ==========")

print("\nTask Type:")
print(result["task_type"])

print("\nIntervention Comparison:")
print(result["results"].to_string(index=False))

print("\nBest Intervention:")
print(result["best_intervention"])

print("\nBest Cross-Validation Score:")
print(result["best_cv_score"])

print("\n========== BEFORE AND AFTER VALIDATION ==========")

print("Baseline CV Score:", result["baseline_cv_score"])

print("Selected CV Score:", result["best_cv_score"])

print("Baseline Test Score:", result["baseline_test_score"])

print("Selected Test Score:", result["selected_test_score"])

print("Test Improvement:", result["test_improvement"])

print("Improvement Percentage:", result["improvement_percentage"])

print("Intervention Improved:", result["intervention_improved"])