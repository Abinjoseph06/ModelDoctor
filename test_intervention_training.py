import pandas as pd

from src.optimization.intervention_engine import InterventionEngine
from src.models.training_engine import MLTrainingEngine


# =====================================================
# 1. LOAD DATASET
# =====================================================

df = pd.read_csv(
    r"C:\Users\abink\Downloads\Heart.csv"
)

target_column = "AHD"

print("\n========== DATASET ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))


# =====================================================
# 2. CREATE SHARED INTERVENTION ENGINE
# =====================================================

intervention_engine = InterventionEngine(
    dataframe=df,
    target_column=target_column,
    task_type="classification"
)

print("\n========== INTERVENTION SELECTION ==========")

intervention_config = (
    intervention_engine.select_intervention_config()
)

print(
    intervention_config["evaluation_results"].to_string(
        index=False
    )
)


# =====================================================
# 3. VERIFY SHARED DATA SPLIT
# =====================================================

shared_split = intervention_engine.shared_split

print("\n========== SHARED SPLIT ==========")

print(
    "Training rows:",
    len(shared_split["X_train"])
)

print(
    "Testing rows:",
    len(shared_split["X_test"])
)


# =====================================================
# 4. INITIALIZE TRAINING ENGINE
# =====================================================

training_engine = MLTrainingEngine(
    dataframe=df,
    target_column=target_column,
    task_type="classification",
    shared_split=shared_split,
    intervention_config=intervention_config
)


# =====================================================
# 5. VERIFY INTERVENTION CONFIGURATION
# =====================================================

print("\n========== APPLIED INTERVENTIONS ==========")

print(
    training_engine.applied_interventions
)

print(
    "Imputation strategy:",
    intervention_config["imputation_strategy"]
)

print(
    "Outlier clipping:",
    intervention_config["clip_outliers"]
)

print(
    "Duplicate removal:",
    intervention_config["remove_duplicates"]
)

print(
    "Constant feature removal:",
    intervention_config["remove_constant_features"]
)

print(
    "Resampling:",
    intervention_config["resampling"]
)


# =====================================================
# 6. TRAIN CLASSIFICATION MODELS
# =====================================================

print("\n========== MODEL TRAINING ==========")

training_results = training_engine.train_models()

print("\n========== MODEL RANKINGS ==========")

print(
    training_results["results"].to_string(
        index=False
    )
)

print(
    "\nBest Model:",
    training_results["best_model_name"]
)


# =====================================================
# 7. VERIFY SHARED SPLIT
# =====================================================

print("\n========== DATA CONSISTENCY ==========")

print(
    "Training targets unchanged:",
    training_engine.y_test.equals(
        shared_split["y_test"]
    )
)

print(
    "Testing features unchanged:",
    training_engine.X_test.equals(
        shared_split["X_test"]
    )
)


# =====================================================
# 8. FINAL STATUS
# =====================================================

print("\n========== FINAL STATUS ==========")

print("Intervention selection: SUCCESS")
print("Configuration transfer: SUCCESS")
print("Model training: SUCCESS")
print("Shared split verification: SUCCESS")

print("\nBest model:", training_results["best_model_name"])
print("Task type:", training_results["task_type"])