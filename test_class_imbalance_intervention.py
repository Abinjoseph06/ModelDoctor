import pandas as pd
from sklearn.datasets import make_classification

from src.optimization.intervention_engine import InterventionEngine


# Generate an imbalanced classification dataset
X, y = make_classification(
    n_samples=500,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    n_classes=2,
    weights=[0.90, 0.10],
    flip_y=0.02,
    random_state=42
)

df = pd.DataFrame(
    X,
    columns=[
        "Feature_1",
        "Feature_2",
        "Feature_3",
        "Feature_4",
        "Feature_5",
        "Feature_6"
    ]
)

df["Target"] = y

print("Original Dataset Shape:", df.shape)

print("\nOriginal Class Distribution:")
print(df["Target"].value_counts())

# Initialize intervention engine
engine = InterventionEngine(
    dataframe=df,
    target_column="Target",
    task_type="classification"
)

# Evaluate SMOTE intervention
results = engine.evaluate_class_imbalance_intervention()

print("\n========== CLASS IMBALANCE INTERVENTION ==========")

print("\nOriginal Training Distribution:")
print(results["original_class_distribution"])

print("\nBalanced Training Distribution:")
print(results["balanced_class_distribution"])

print("\nBaseline CV Score:")
print(results["baseline_cv_score"])

print("\nSMOTE CV Score:")
print(results["smote_cv_score"])

print("\nCV Improvement:")
print(results["cv_improvement"])

print("\nBaseline Test Metrics:")
print(results["baseline_test_metrics"])

print("\nSMOTE Test Metrics:")
print(results["smote_test_metrics"])

print("\nTest Improvement:")
print(results["test_improvement"])

print("\nSelected Method:")
print(results["selected_method"])

print("\nIntervention Improved:")
print(results["intervention_improved"])