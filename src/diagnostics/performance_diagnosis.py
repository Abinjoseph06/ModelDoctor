import pandas as pd


class PerformanceDiagnosis:

    def __init__(self, results, task_type):

        self.results = results.copy()
        self.task_type = task_type.lower()

        if self.task_type not in ["classification", "regression"]:
            raise ValueError(
                "Task type must be classification or regression."
            )

    def diagnose_models(self):

        diagnoses = []

        if self.task_type == "classification":

            train_column = "Train F1 Score"
            test_column = "Test F1 Score"

        else:

            train_column = "Train R2 Score"
            test_column = "Test R2 Score"

        required_columns = [
            "Model",
            train_column,
            test_column
        ]

        for column in required_columns:

            if column not in self.results.columns:
                raise ValueError(
                    f"Required column missing: {column}"
                )

        for _, row in self.results.iterrows():

            model_name = row["Model"]

            train_score = row[train_column]
            test_score = row[test_column]

            if pd.isna(train_score) or pd.isna(test_score):

                diagnosis = "Insufficient evaluation data"

            else:

                gap = train_score - test_score

                if train_score < 0.60 and test_score < 0.60:

                    diagnosis = "Possible Underfitting"

                elif gap > 0.15:

                    diagnosis = "Overfitting"

                elif train_score >= 0.80 and test_score >= 0.80:

                    diagnosis = "Good Generalization"

                else:

                    diagnosis = "Moderate Performance"

            diagnoses.append({
                "Model": model_name,
                "Training Score": train_score,
                "Testing Score": test_score,
                "Performance Gap": (
                    round(train_score - test_score, 4)
                    if pd.notna(train_score) and pd.notna(test_score)
                    else None
                ),
                "Diagnosis": diagnosis
            })

        return pd.DataFrame(diagnoses)