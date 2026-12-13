import optuna
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    KFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.linear_model import LogisticRegression, Ridge


class OptimizationEngine:

    def __init__(
        self,
        dataframe,
        target_column,
        task_type,
        n_trials=20,
        random_state=42
    ):

        self.df = dataframe.copy()
        self.target_column = target_column
        self.task_type = task_type.lower()
        self.n_trials = n_trials
        self.random_state = random_state

        if target_column not in self.df.columns:
            raise ValueError("Target column not found.")

        if self.task_type not in ["classification", "regression"]:
            raise ValueError(
                "Task type must be classification or regression."
            )

        self.df = self.df.dropna(
            subset=[self.target_column]
        )

        self.X = self.df.drop(
            columns=[self.target_column]
        )

        self.y = self.df[self.target_column]

        if self.X.empty:
            raise ValueError("No input features available.")

        if self.y.nunique() < 2:
            raise ValueError(
                "Target must contain at least two unique values."
            )

        if self.task_type == "regression":

            if not pd.api.types.is_numeric_dtype(self.y):
                raise ValueError(
                    "Regression target must be numerical."
                )

        if self.task_type == "classification":

            if self.y.value_counts().min() < 2:
                raise ValueError(
                    "Each classification class must contain "
                    "at least two records."
                )

        self.X_train, self.X_test, self.y_train, self.y_test = (
            train_test_split(
                self.X,
                self.y,
                test_size=0.2,
                random_state=self.random_state,
                stratify=self.y
                if self.task_type == "classification"
                else None
            )
        )

        self.preprocessor = self._create_preprocessor()

    # ==========================================
    # 1. DATA PREPROCESSING
    # ==========================================

    def _create_preprocessor(self):

        numeric_features = self.X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_features = self.X.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        transformers = []

        if numeric_features:

            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            transformers.append(
                ("numeric", numeric_pipeline, numeric_features)
            )

        if categorical_features:

            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_features
                )
            )

        if not transformers:
            raise ValueError("No usable input features found.")

        return ColumnTransformer(transformers)

    # ==========================================
    # 2. CROSS-VALIDATION
    # ==========================================

    def _get_cv(self):

        if self.task_type == "classification":

            smallest_class = self.y_train.value_counts().min()

            cv_splits = min(5, int(smallest_class))

            if cv_splits < 2:
                raise ValueError(
                    "Not enough training samples for cross-validation."
                )

            return StratifiedKFold(
                n_splits=cv_splits,
                shuffle=True,
                random_state=self.random_state
            )

        cv_splits = min(5, len(self.X_train))

        if cv_splits < 2:
            raise ValueError(
                "Not enough training samples for cross-validation."
            )

        return KFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=self.random_state
        )

    # ==========================================
    # 3. MODEL BUILDING
    # ==========================================

    def _build_model(self, model_name, trial=None):

        if self.task_type == "classification":

            if model_name == "Logistic Regression":

                if trial is None:

                    model = LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=self.random_state
                    )

                else:

                    model = LogisticRegression(
                        C=trial.suggest_float(
                            "C", 0.001, 100, log=True
                        ),
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=self.random_state
                    )

            elif model_name == "Random Forest":

                if trial is None:

                    model = RandomForestClassifier(
                        n_estimators=100,
                        random_state=self.random_state,
                        class_weight="balanced"
                    )

                else:

                    model = RandomForestClassifier(
                        n_estimators=trial.suggest_int(
                            "n_estimators", 50, 300
                        ),
                        max_depth=trial.suggest_int(
                            "max_depth", 2, 20
                        ),
                        min_samples_split=trial.suggest_int(
                            "min_samples_split", 2, 10
                        ),
                        min_samples_leaf=trial.suggest_int(
                            "min_samples_leaf", 1, 5
                        ),
                        class_weight="balanced",
                        random_state=self.random_state
                    )

            else:

                raise ValueError(
                    "Supported classification models: "
                    "Logistic Regression, Random Forest."
                )

        else:

            if model_name == "Ridge Regression":

                if trial is None:

                    model = Ridge()

                else:

                    model = Ridge(
                        alpha=trial.suggest_float(
                            "alpha", 0.001, 100, log=True
                        )
                    )

            elif model_name == "Random Forest":

                if trial is None:

                    model = RandomForestRegressor(
                        n_estimators=100,
                        random_state=self.random_state
                    )

                else:

                    model = RandomForestRegressor(
                        n_estimators=trial.suggest_int(
                            "n_estimators", 50, 300
                        ),
                        max_depth=trial.suggest_int(
                            "max_depth", 2, 20
                        ),
                        min_samples_split=trial.suggest_int(
                            "min_samples_split", 2, 10
                        ),
                        min_samples_leaf=trial.suggest_int(
                            "min_samples_leaf", 1, 5
                        ),
                        random_state=self.random_state
                    )

            else:

                raise ValueError(
                    "Supported regression models: "
                    "Ridge Regression, Random Forest."
                )

        return Pipeline([
            ("preprocessor", self.preprocessor),
            ("model", model)
        ])

    # ==========================================
    # 4. SCORING
    # ==========================================

    def _get_scoring(self):

        if self.task_type == "classification":
            return "f1_weighted"

        return "neg_root_mean_squared_error"

    # ==========================================
    # 5. MODEL EVALUATION
    # ==========================================

    def _evaluate_model(self, model):

        model.fit(
            self.X_train,
            self.y_train
        )

        predictions = model.predict(self.X_test)

        if self.task_type == "classification":

            return {
                "Accuracy": round(
                    accuracy_score(
                        self.y_test,
                        predictions
                    ), 4
                ),

                "Precision": round(
                    precision_score(
                        self.y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                ),

                "Recall": round(
                    recall_score(
                        self.y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                ),

                "F1 Score": round(
                    f1_score(
                        self.y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ), 4
                )
            }

        rmse = np.sqrt(
            mean_squared_error(
                self.y_test,
                predictions
            )
        )

        return {
            "MAE": round(
                mean_absolute_error(
                    self.y_test,
                    predictions
                ), 4
            ),

            "RMSE": round(float(rmse), 4),

            "R2 Score": round(
                r2_score(
                    self.y_test,
                    predictions
                ), 4
            )
        }

    # ==========================================
    # 6. OPTIMIZATION AND MODEL SELECTION
    # ==========================================

    def optimize_model(self, model_name):

        cv = self._get_cv()
        scoring = self._get_scoring()

        # --------------------------------------
        # BASELINE MODEL
        # --------------------------------------

        baseline_model = self._build_model(
            model_name
        )

        baseline_scores = cross_val_score(
            baseline_model,
            self.X_train,
            self.y_train,
            cv=cv,
            scoring=scoring
        )

        baseline_cv_score = float(
            np.mean(baseline_scores)
        )

        # --------------------------------------
        # OPTUNA OBJECTIVE FUNCTION
        # --------------------------------------

        def objective(trial):

            model = self._build_model(
                model_name,
                trial
            )

            scores = cross_val_score(
                model,
                self.X_train,
                self.y_train,
                cv=cv,
                scoring=scoring
            )

            return float(np.mean(scores))

        # Both metrics are oriented so that
        # higher values represent better performance.

        study = optuna.create_study(
            direction="maximize"
        )

        study.optimize(
            objective,
            n_trials=self.n_trials,
            show_progress_bar=False
        )

        optimized_cv_score = float(
            study.best_value
        )

        # --------------------------------------
        # OPTIMIZED MODEL
        # --------------------------------------

        optimized_model = self._build_model(
            model_name,
            study.best_trial
        )

        # --------------------------------------
        # AUTOMATIC MODEL SELECTION
        # --------------------------------------

        if optimized_cv_score > baseline_cv_score:

            selected_model = optimized_model

            selected_model_name = "Optimized Model"

            selection_reason = (
                "Optimized model achieved a better "
                "cross-validation score."
            )

        else:

            selected_model = baseline_model

            selected_model_name = "Baseline Model"

            selection_reason = (
                "Baseline model achieved an equal or better "
                "cross-validation score. Optimization was "
                "not accepted."
            )

        # --------------------------------------
        # TEST SET EVALUATION
        # --------------------------------------

        baseline_test_metrics = self._evaluate_model(
            baseline_model
        )

        optimized_test_metrics = self._evaluate_model(
            optimized_model
        )

        selected_test_metrics = self._evaluate_model(
            selected_model
        )

        # --------------------------------------
        # FINAL RESULTS
        # --------------------------------------

        return {

            "Model": model_name,

            "Baseline CV Score": round(
                baseline_cv_score, 4
            ),

            "Optimized CV Score": round(
                optimized_cv_score, 4
            ),

            "Best Parameters": study.best_params,

            "Baseline Test Metrics": baseline_test_metrics,

            "Optimized Test Metrics": optimized_test_metrics,

            "Selected Model": selected_model_name,

            "Selection Reason": selection_reason,

            "Selected Test Metrics": selected_test_metrics,

            "Best Model": selected_model

        }