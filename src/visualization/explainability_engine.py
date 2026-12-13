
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

        self.y_test = None

    # =====================================================
    # SET TEST TARGET
    # =====================================================

    def set_test_target(self, y_test):

        if len(y_test) != len(self.X_test):
            raise ValueError(
                "Test features and target must have equal lengths."
            )

        self.y_test = y_test.copy()

    # =====================================================
    # PERMUTATION FEATURE IMPORTANCE
    # =====================================================

    def calculate_permutation_importance(self):

        if self.y_test is None:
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

    # =====================================================
    # SHAP CATEGORICAL ENCODING
    # =====================================================

    def _prepare_shap_data(self):

        combined = pd.concat(
            [self.X_train, self.X_test],
            axis=0
        )

        self.categorical_mappings = {}

        encoded = pd.DataFrame(
            index=combined.index
        )

        for column in self.feature_names:

            if pd.api.types.is_numeric_dtype(combined[column]):

                encoded[column] = pd.to_numeric(
                    combined[column],
                    errors="coerce"
                ).astype(float)

            else:

                categories = pd.Categorical(
                    combined[column]
                ).categories

                self.categorical_mappings[column] = categories

                encoded[column] = pd.Categorical(
                    combined[column],
                    categories=categories
                ).codes.astype(float)

        encoded = encoded.replace(
            [np.inf, -np.inf],
            np.nan
        )

        encoded_train = encoded.loc[
            self.X_train.index
        ].copy()

        encoded_test = encoded.loc[
            self.X_test.index
        ].copy()

        return encoded_train, encoded_test

    # =====================================================
    # DECODE SHAP INPUT BEFORE MODEL PREDICTION
    # =====================================================

    def _decode_shap_data(self, encoded_data):

        if isinstance(encoded_data, pd.DataFrame):

            values = encoded_data.to_numpy()

        else:

            values = np.asarray(encoded_data)

        if values.ndim == 1:

            values = values.reshape(1, -1)

        decoded = pd.DataFrame(
            values,
            columns=self.feature_names
        )

        for column, categories in self.categorical_mappings.items():

            codes = decoded[column].to_numpy()

            decoded_values = []

            for code in codes:

                if not np.isfinite(code):

                    decoded_values.append(np.nan)

                elif int(code) < 0:

                    decoded_values.append(np.nan)

                else:

                    decoded_values.append(
                        categories[int(code)]
                    )

            decoded[column] = decoded_values

        return decoded

    # =====================================================
    # MODEL PREDICTION FUNCTION
    # =====================================================

    def _get_prediction_function(self):

        if (
            self.task_type == "classification"
            and hasattr(self.model, "predict_proba")
        ):

            def prediction_function(encoded_data):

                original_data = self._decode_shap_data(
                    encoded_data
                )

                return self.model.predict_proba(
                    original_data
                )

        else:

            def prediction_function(encoded_data):

                original_data = self._decode_shap_data(
                    encoded_data
                )

                return self.model.predict(
                    original_data
                )

        return prediction_function

    # =====================================================
    # LOCAL SHAP EXPLANATIONS
    # =====================================================

    def explain_predictions(self, sample_size=5):

        encoded_train, encoded_test = self._prepare_shap_data()

        background = encoded_train.sample(
            n=min(30, len(encoded_train)),
            random_state=self.random_state
        )

        samples = encoded_test.head(
            min(sample_size, len(encoded_test))
        )

        prediction_function = self._get_prediction_function()

        masker = shap.maskers.Independent(
            background
        )

        explainer = shap.Explainer(
            prediction_function,
            masker,
            algorithm="permutation"
        )

        explanations = explainer(
            samples,
            max_evals=2 * len(self.feature_names) + 1
        )

        values = np.asarray(
            explanations.values
        )

        # Handle classification output dimensions.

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

    # =====================================================
    # GLOBAL SHAP EXPLANATIONS
    # =====================================================

    def generate_global_explanation(self, sample_size=5):

        explanation_table = self.explain_predictions(
            sample_size=sample_size
        )

        global_importance = explanation_table.mean(
            axis=0
        )

        result = pd.DataFrame({

            "Feature": global_importance.index,

            "Mean Absolute SHAP Value": global_importance.values

        })

        return result.sort_values(
            by="Mean Absolute SHAP Value",
            ascending=False
        ).reset_index(drop=True)
