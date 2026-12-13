import pandas as pd

from src.optimization.intervention_engine import InterventionEngine
from src.models.training_engine import MLTrainingEngine


# ==========================================
# CREATE TEST DATASET
# ==========================================

df = pd.read_csv(r"C:\Users\abink\Downloads\Heart.csv")

target_column = "AHD"


# ==========================================
# CREATE INTERVENTION ENGINE
# ==========================================

intervention_engine = InterventionEngine(
    dataframe=df,
    target_column=target_column,
    task_type="classification"
)

shared_split = intervention_engine.shared_split


# ==========================================
# CREATE TRAINING ENGINE
# ==========================================

training_engine = MLTrainingEngine(
    dataframe=df,
    target_column=target_column,
    task_type="classification",
    shared_split=shared_split
)


# ==========================================
# VERIFY TRAINING DATA
# ==========================================

print("\n========== SHARED SPLIT VERIFICATION ==========")

print(
    "Intervention Training Rows:",
    len(intervention_engine.X_train)
)

print(
    "Training Engine Training Rows:",
    len(training_engine.X_train)
)

print(
    "Intervention Testing Rows:",
    len(intervention_engine.X_test)
)

print(
    "Training Engine Testing Rows:",
    len(training_engine.X_test)
)


# ==========================================
# VERIFY IDENTICAL RECORDS
# ==========================================

print("\n========== DATA CONSISTENCY ==========")

print(
    "Training Data Identical:",
    intervention_engine.X_train.equals(
        training_engine.X_train
    )
)

print(
    "Testing Data Identical:",
    intervention_engine.X_test.equals(
        training_engine.X_test
    )
)

print(
    "Training Targets Identical:",
    intervention_engine.y_train.equals(
        training_engine.y_train
    )
)

print(
    "Testing Targets Identical:",
    intervention_engine.y_test.equals(
        training_engine.y_test
    )
)


# ==========================================
# TRAIN MODELS
# ==========================================

print("\n========== MODEL TRAINING ==========")

results = training_engine.train_models()

print("\nTask Type:", results["task_type"])

print("\nModel Rankings:")

print(
    results["results"].to_string(index=False)
)

print("\nBest Model:", results["best_model_name"])

print("\nModel Errors:", results["errors"])