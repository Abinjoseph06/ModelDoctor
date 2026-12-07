import numpy as np
import pandas as pd
import shap

from sklearn.inspection import permutation_importance


class ExplainabilityEngine:

    def __init__(
        self,
        trained_model,
        X_train,
        X_test,
        task_type,
        random_state=42
    ):
        self.model = trained_model
        self.X_train = X_train.copy()
        self.X_test = X_test.copy()
        self.task_type = task_type.lower()
        self.random_state = random_state

        if self.task_type not in ["classification", "regression"]:
            raise ValueError(
                "Task type must be classification or regression."
            )

        if self.X_train.empty or self.X_test.empty:
            raise ValueError(
                "Training and testing data cannot be empty."
            )

        self.feature_names = self.X_train.columns.tolist()

    def set_test_target(self, y_test):

        if len(y_test) != len(self.X_test):
            raise ValueError(
                "Test features and target must have equal lengths."
            )

        self.y_test = y_test.copy()

    def calculate_permutation_importance(self):

        if not hasattr(self, "y_test"):
            raise ValueError(
                "Call set_test_target() before calculating importance."
            )

        scoring = (
            "f1_weighted"
            if self.task_type == "classification"
            else "neg_root_mean_squared_error"
        )

        result = permutation_importance(
            self.model,
            self.X_test,
            self.y_test,
            n_repeats=10,
            random_state=self.random_state,
            scoring=scoring
        )

        importance = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": result.importances_mean,
            "Standard Deviation": result.importances_std
        })

        return importance.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

    def _get_prediction_function(self):

        if (
            self.task_type == "classification"
            and hasattr(self.model, "predict_proba")
        ):
            return self.model.predict_proba

        return self.model.predict

    def explain_predictions(self, sample_size=5):

        background = self.X_train.sample(
            n=min(30, len(self.X_train)),
            random_state=self.random_state
        )

        samples = self.X_test.head(
            min(sample_size, len(self.X_test))
        )

        prediction_function = self._get_prediction_function()

        masker = shap.maskers.Independent(background)

        explainer = shap.Explainer(
            prediction_function,
            masker,
            algorithm="permutation"
        )

        explanations = explainer(
            samples,
            max_evals=2 * len(self.feature_names) + 1
        )

        values = np.asarray(explanations.values)

        if values.ndim == 3:
            importance_values = np.mean(
                np.abs(values),
                axis=2
            )
        else:
            importance_values = np.abs(values)

        explanation_table = pd.DataFrame(
            importance_values,
            columns=self.feature_names,
            index=samples.index
        )

        return explanation_table

    def generate_global_explanation(self, sample_size=5):

        explanation_table = self.explain_predictions(
            sample_size=sample_size
        )

        global_importance = explanation_table.mean(axis=0)

        result = pd.DataFrame({
            "Feature": global_importance.index,
            "Mean Absolute SHAP Value": global_importance.values
        })

        return result.sort_values(
            by="Mean Absolute SHAP Value",
            ascending=False
        ).reset_index(drop=True)