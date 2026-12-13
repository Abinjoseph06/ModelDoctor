import pandas as pd

from src.optimization.intervention_engine import InterventionEngine


# Load Heart Disease dataset
df = pd.read_csv(
    r"C:\Users\abink\Downloads\Heart.csv"
)

target_column = "AHD"

# Initialize intervention engine
engine = InterventionEngine(
    dataframe=df,
    target_column=target_column,
    task_type="classification"
)

# Preserve test data for verification
original_test_X = engine.X_test.copy()
original_test_y = engine.y_test.copy()

print("\n========== CV-ONLY INTERVENTION SELECTION ==========")

config = engine.select_intervention_config()

print("\n========== INTERVENTION RESULTS ==========")

print(config["evaluation_results"].to_string(index=False))

print("\n========== SELECTED CONFIGURATION ==========")

for key, value in config.items():

    if key != "evaluation_results":
        print(f"{key}: {value}")

print("\n========== TEST DATA VERIFICATION ==========")

print(
    "Test features unchanged:",
    engine.X_test.equals(original_test_X)
)

print(
    "Test targets unchanged:",
    engine.y_test.equals(original_test_y)
)

print("\n========== FINAL STATUS ==========")

if (
    engine.X_test.equals(original_test_X)
    and engine.y_test.equals(original_test_y)
):
    print("SUCCESS: Test data remained unchanged.")
else:
    print("ERROR: Test data was modified.")