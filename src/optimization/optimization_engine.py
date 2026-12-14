import optuna
import pandas as pd
import numpy as np

from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

from src.optimization.data_splitter import SharedDataSplitter


# =========================================================
# IQR OUTLIER CLIPPER
# =========================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):

        X = np.asarray(X, dtype=float)

        self.q1_ = np.nanpercentile(X, 25, axis=0)
        self.q3_ = np.nanpercentile(X, 75, axis=0)

        iqr = self.q3_ - self.q1_

        self.lower_ = self.q1_ - self.factor * iqr
        self.upper_ = self.q3_ + self.factor * iqr

        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return np.clip(
            X,
            self.lower_,
            self.upper_
        )


# =========================================================
# OPTIMIZATION ENGINE
# =========================================================

class OptimizationEngine:

    def __init__(
        self,
        dataframe,
        target_column,
        task_type,
        n_trials=20,
        random_state=42,
        shared_split=None,
        intervention_config=None
    ):

        self.dataframe = dataframe.copy()
        self.target_column = target_column
        self.task_type = task_type.lower()

        self.n_trials = n_trials
        self.random_state = random_state

        self.intervention_config = intervention_config or {}

        # -------------------------------------------------
        # VALIDATE DATASET
        # -------------------------------------------------

        if target_column not in self.dataframe.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        if self.task_type not in ["classification", "regression"]:
            raise ValueError(
                "task_type must be classification or regression."
            )

        if self.dataframe[target_column].isnull().any():
            raise ValueError(
                "Target column contains missing values. "
                "Please handle them before optimization."
            )

        # -------------------------------------------------
        # SHARED TRAIN / TEST SPLIT
        # -------------------------------------------------

        if shared_split is not None:

            self.shared_split = shared_split

            if isinstance(shared_split, dict):

                 self.X_train = shared_split["X_train"].copy()
                 self.X_test = shared_split["X_test"].copy()

                 self.y_train = shared_split["y_train"].copy()
                 self.y_test = shared_split["y_test"].copy()

            else:

                self.X_train = shared_split.X_train.copy()
                self.X_test = shared_split.X_test.copy()

                self.y_train = shared_split.y_train.copy()
                self.y_test = shared_split.y_test.copy()

        else:

            self.shared_split = SharedDataSplitter(
                dataframe=self.dataframe,
                target_column=self.target_column,
                task_type=self.task_type,
                random_state=self.random_state
            )

            self.X_train = self.shared_split.X_train.copy()
            self.X_test = self.shared_split.X_test.copy()

            self.y_train = self.shared_split.y_train.copy()
            self.y_test = self.shared_split.y_test.copy()

        # -------------------------------------------------
        # VALIDATE TARGET
        # -------------------------------------------------

        if self.y_train.nunique() < 2:
            raise ValueError(
                "Training target must contain at least two unique values."
            )

        if self.task_type == "regression":

            if not pd.api.types.is_numeric_dtype(self.y_train):
                raise ValueError(
                    "Regression requires a numeric target column."
                )

        # -------------------------------------------------
        # APPLY TRAINING INTERVENTIONS
        # -------------------------------------------------

        self._apply_interventions()

        # -------------------------------------------------
        # DETECT FEATURE TYPES
        # -------------------------------------------------

        self.numeric_features = (
            self.X_train
            .select_dtypes(include=np.number)
            .columns.tolist()
        )

        self.categorical_features = (
            self.X_train
            .select_dtypes(exclude=np.number)
            .columns.tolist()
        )

        # -------------------------------------------------
        # BUILD PREPROCESSOR
        # -------------------------------------------------

        self.preprocessor = self._build_preprocessor()

        # -------------------------------------------------
        # CROSS VALIDATION CONFIGURATION
        # -------------------------------------------------

        if self.task_type == "classification":

            smallest_class = self.y_train.value_counts().min()

            self.n_splits = min(
                5,
                int(smallest_class)
            )

            if self.n_splits < 2:
                raise ValueError(
                    "Not enough samples in the smallest class "
                    "for cross-validation."
                )

            self.cv = StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=self.random_state
            )

            self.scoring = "f1_weighted"

        else:

            self.n_splits = min(
                5,
                len(self.X_train)
            )

            if self.n_splits < 2:
                raise ValueError(
                    "Not enough training samples for cross-validation."
                )

            self.cv = KFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=self.random_state
            )

            self.scoring = "neg_root_mean_squared_error"

        # -------------------------------------------------
        # IMBALANCE CONFIGURATION
        # -------------------------------------------------

        self.use_oversampling = (
            self.task_type == "classification"
            and self.intervention_config.get(
                "handle_imbalance",
                False
            )
        )

        # Maximum safe KNN neighbors based on the
        # smallest training fold.
        self.max_neighbors = max(
            1,
            len(self.X_train) - int(
                np.ceil(len(self.X_train) / self.n_splits)
            )
        )

    # =====================================================
    # APPLY INTERVENTIONS
    # =====================================================

    def _apply_interventions(self):

        # Remove duplicate records from training data only.
        if self.intervention_config.get(
            "remove_duplicates",
            False
        ):

            combined = self.X_train.copy()
            combined[self.target_column] = self.y_train

            combined = combined.drop_duplicates()

            self.y_train = combined[self.target_column]

            self.X_train = combined.drop(
                columns=[self.target_column]
            )

        # Remove constant features using training data only.
        if self.intervention_config.get(
            "remove_constant_features",
            False
        ):

            constant_columns = [
                column
                for column in self.X_train.columns
                if self.X_train[column].nunique(dropna=False) <= 1
            ]

            self.X_train = self.X_train.drop(
                columns=constant_columns,
                errors="ignore"
            )

            self.X_test = self.X_test.drop(
                columns=constant_columns,
                errors="ignore"
            )

        self.applied_interventions = {
            "Duplicate Removal": self.intervention_config.get(
                "remove_duplicates",
                False
            ),
            "Constant Feature Removal": self.intervention_config.get(
                "remove_constant_features",
                False
            ),
            "Oversampling": self.use_oversampling
            if hasattr(self, "use_oversampling")
            else False
        }

    # =====================================================
    # BUILD PREPROCESSOR
    # =====================================================

    def _build_preprocessor(self):

        numeric_steps = [
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]

        if self.intervention_config.get(
            "clip_outliers",
            False
        ):

            numeric_steps.append(
                ("iqr_clipper", IQRClipper())
            )

        numeric_steps.append(
            ("scaler", StandardScaler())
        )

        numeric_pipeline = Pipeline(
            steps=numeric_steps
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]
        )

        transformers = []

        if self.numeric_features:

            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    self.numeric_features
                )
            )

        if self.categorical_features:

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    self.categorical_features
                )
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

    # =====================================================
    # BUILD MODEL
    # =====================================================

    def _build_model(self, model_name, trial=None):
        # Normalize model names for regression
        if self.task_type == "regression":
            if model_name == "Random Forest":
                 model_name = "Random Forest Regressor"
        # -------------------------------------------------
        # CLASSIFICATION MODELS
        # -------------------------------------------------

        if self.task_type == "classification":

            if model_name == "Logistic Regression":

                C = (
                    trial.suggest_float(
                        "C",
                        0.001,
                        100,
                        log=True
                    )
                    if trial else 1.0
                )

                return LogisticRegression(
                    C=C,
                    max_iter=3000,
                    random_state=self.random_state
                )

            elif model_name in [
                "Decision Tree",
                "Decision Tree Classifier"
            ]:

                max_depth = (
                    trial.suggest_int(
                        "max_depth",
                        2,
                        30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split",
                        2,
                        20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf",
                        1,
                        10
                    )
                    if trial else 1
                )

                return DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    random_state=self.random_state
                )

            elif model_name == "Random Forest":

                n_estimators = (
                    trial.suggest_int(
                        "n_estimators",
                        50,
                        400
                    )
                    if trial else 100
                )

                max_depth = (
                    trial.suggest_int(
                        "max_depth",
                        3,
                        30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split",
                        2,
                        20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf",
                        1,
                        10
                    )
                    if trial else 1
                )

                return RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=-1
                )

            elif model_name in [
                "SVM",
                "Support Vector Machine"
            ]:

                C = (
                    trial.suggest_float(
                        "C",
                        0.001,
                        100,
                        log=True
                    )
                    if trial else 1.0
                )

                kernel = (
                    trial.suggest_categorical(
                        "kernel",
                        ["linear", "rbf"]
                    )
                    if trial else "rbf"
                )

                gamma = (
                    trial.suggest_categorical(
                        "gamma",
                        ["scale", "auto"]
                    )
                    if trial else "scale"
                )

                return SVC(
                    C=C,
                    kernel=kernel,
                    gamma=gamma,
                    random_state=self.random_state
                )

            elif model_name in [
                "KNN",
                "K-Nearest Neighbors"
            ]:

                n_neighbors = (
                    trial.suggest_int(
                        "n_neighbors",
                        1,
                        self.max_neighbors
                    )
                    if trial else min(
                        5,
                        self.max_neighbors
                    )
                )

                weights = (
                    trial.suggest_categorical(
                        "weights",
                        ["uniform", "distance"]
                    )
                    if trial else "uniform"
                )

                p = (
                    trial.suggest_int(
                        "p",
                        1,
                        2
                    )
                    if trial else 2
                )

                return KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    p=p
                )

        # -------------------------------------------------
        # REGRESSION MODELS
        # -------------------------------------------------

        else:

            if model_name == "Linear Regression":

                return LinearRegression()

            elif model_name == "Ridge Regression":

                alpha = (
                    trial.suggest_float(
                        "alpha",
                        0.0001,
                        100,
                        log=True
                    )
                    if trial else 1.0
                )

                return Ridge(
                    alpha=alpha
                )

            elif model_name == "Lasso Regression":

                alpha = (
                    trial.suggest_float(
                        "alpha",
                        0.0001,
                        10,
                        log=True
                    )
                    if trial else 1.0
                )

                return Lasso(
                    alpha=alpha,
                    max_iter=10000
                )

            elif model_name == "Decision Tree Regressor":

                max_depth = (
                    trial.suggest_int(
                        "max_depth",
                        2,
                        30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split",
                        2,
                        20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf",
                        1,
                        10
                    )
                    if trial else 1
                )

                return DecisionTreeRegressor(
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    random_state=self.random_state
                )

            elif model_name == "Random Forest Regressor":

                n_estimators = (
                    trial.suggest_int(
                        "n_estimators",
                        50,
                        400
                    )
                    if trial else 100
                )

                max_depth = (
                    trial.suggest_int(
                        "max_depth",
                        3,
                        30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split",
                        2,
                        20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf",
                        1,
                        10
                    )
                    if trial else 1
                )

                return RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    random_state=self.random_state,
                    n_jobs=-1
                )

            elif model_name == "SVR":

                C = (
                    trial.suggest_float(
                        "C",
                        0.01,
                        100,
                        log=True
                    )
                    if trial else 1.0
                )

                epsilon = (
                    trial.suggest_float(
                        "epsilon",
                        0.01,
                        1.0
                    )
                    if trial else 0.1
                )

                kernel = (
                    trial.suggest_categorical(
                        "kernel",
                        ["linear", "rbf"]
                    )
                    if trial else "rbf"
                )

                gamma = (
                    trial.suggest_categorical(
                        "gamma",
                        ["scale", "auto"]
                    )
                    if trial else "scale"
                )

                return SVR(
                    C=C,
                    epsilon=epsilon,
                    kernel=kernel,
                    gamma=gamma
                )

        raise ValueError(
            f"Unsupported model '{model_name}' "
            f"for {self.task_type}."
        )

    # =====================================================
    # BUILD COMPLETE ML PIPELINE
    # =====================================================

    def _build_pipeline(self, model_name, trial=None):

        model = self._build_model(
            model_name,
            trial
        )

        steps = [
            ("preprocessor", clone(self.preprocessor))
        ]

        if self.use_oversampling:

            steps.append(
                (
                    "oversampler",
                    RandomOverSampler(
                        random_state=self.random_state
                    )
                )
            )

        steps.append(
            ("model", model)
        )

        return ImbPipeline(
            steps=steps
        )

    # =====================================================
    # CROSS VALIDATION
    # =====================================================

    def _cross_validate_model(self, model_name, trial=None):

        pipeline = self._build_pipeline(
            model_name,
            trial
        )

        scores = cross_val_score(
            pipeline,
            self.X_train,
            self.y_train,
            cv=self.cv,
            scoring=self.scoring,
            n_jobs=1,
            error_score="raise"
        )

        return float(np.mean(scores))

    # =====================================================
    # EVALUATE MODEL ON TEST DATA
    # =====================================================

    def _evaluate_model(self, model_name, trial=None):

        pipeline = self._build_pipeline(
            model_name,
            trial
        )

        pipeline.fit(
            self.X_train,
            self.y_train
        )

        predictions = pipeline.predict(
            self.X_test
        )

        if self.task_type == "classification":

            metrics = {
                "Accuracy": accuracy_score(
                    self.y_test,
                    predictions
                ),

                "Precision": precision_score(
                    self.y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                "Recall": recall_score(
                    self.y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                "F1 Score": f1_score(
                    self.y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            }

        else:

            mse = mean_squared_error(
                self.y_test,
                predictions
            )

            metrics = {
                "MAE": mean_absolute_error(
                    self.y_test,
                    predictions
                ),

                "RMSE": np.sqrt(mse),

                "R2 Score": r2_score(
                    self.y_test,
                    predictions
                )
            }

        return metrics, pipeline

    # =====================================================
    # MAIN OPTIMIZATION METHOD
    # =====================================================

    def optimize(self, model_name):

        print("\n========== MODELDOCTOR OPTIMIZATION ==========")

        print(
            f"Selected Model: {model_name}"
        )

        print(
            f"Task Type: {self.task_type}"
        )

        # -------------------------------------------------
        # BUILD BASELINE MODEL
        # -------------------------------------------------

        baseline_cv_score = self._cross_validate_model(
            model_name
        )

        baseline_test_metrics, baseline_pipeline = (
            self._evaluate_model(model_name)
        )

        print(
            f"Baseline CV Score: {baseline_cv_score:.4f}"
        )

        # -------------------------------------------------
        # LINEAR REGRESSION SPECIAL CASE
        # -------------------------------------------------

        if (
            self.task_type == "regression"
            and model_name == "Linear Regression"
        ):

            print(
                "\nLinear Regression has no meaningful "
                "hyperparameters to optimize."
            )

            print(
                "Keeping the original ModelDoctor model."
            )

            result = {
                "Model": model_name,

                "Optimization Applicable": False,

                "Baseline CV Score": baseline_cv_score,

                "Optimized CV Score": baseline_cv_score,

                "CV Improvement": 0.0,

                "Best Parameters": {},

                "Baseline Test Metrics": baseline_test_metrics,

                "Optimized Test Metrics": baseline_test_metrics,

                "Selected Model": "Baseline Model",

                "Selection Reason": (
                    "Linear Regression has no meaningful "
                    "hyperparameters for Optuna optimization. "
                    "The original ModelDoctor model is retained."
                ),

                "Selected Test Metrics": baseline_test_metrics,

                "Best Model": baseline_pipeline,

                "Applied Interventions": self.applied_interventions,

                "Shared Split Used": self.shared_split is not None,

                "Training Rows": len(self.X_train),

                "Testing Rows": len(self.X_test)
            }

            return result

        # -------------------------------------------------
        # OPTUNA OBJECTIVE
        # -------------------------------------------------

        def objective(trial):

            return self._cross_validate_model(
                model_name,
                trial
            )

        # -------------------------------------------------
        # CREATE OPTUNA STUDY
        # -------------------------------------------------

        sampler = optuna.samplers.TPESampler(
            seed=self.random_state
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler
        )

        study.optimize(
            objective,
            n_trials=self.n_trials
        )

        best_params = study.best_params

        optimized_cv_score = float(
            study.best_value
        )

        print(
            f"Optimized CV Score: {optimized_cv_score:.4f}"
        )

        print(
            f"Best Parameters: {best_params}"
        )

        # -------------------------------------------------
        # EVALUATE OPTIMIZED MODEL
        # -------------------------------------------------

        optimized_test_metrics, optimized_pipeline = (
            self._evaluate_model(
                model_name,
                study.best_trial
            )
        )

        # -------------------------------------------------
        # SELECT BASELINE OR OPTIMIZED MODEL
        # -------------------------------------------------

        if optimized_cv_score > baseline_cv_score:

            selected_model = "Optimized Model"

            selected_metrics = optimized_test_metrics

            best_pipeline = optimized_pipeline

            selection_reason = (
                "The optimized model achieved a better "
                "cross-validation score than the baseline model."
            )

        else:

            selected_model = "Baseline Model"

            selected_metrics = baseline_test_metrics

            best_pipeline = baseline_pipeline

            selection_reason = (
                "The baseline model achieved an equal or better "
                "cross-validation score. The baseline model was retained."
            )

        # -------------------------------------------------
        # CALCULATE IMPROVEMENT
        # -------------------------------------------------

        if self.task_type == "regression":

            # CV scores are negative RMSE.
            # A higher score means a lower RMSE.

            cv_improvement = (
                optimized_cv_score - baseline_cv_score
            )

        else:

            cv_improvement = (
                optimized_cv_score - baseline_cv_score
            )

        # -------------------------------------------------
        # FINAL RESULT
        # -------------------------------------------------

        result = {
            "Model": model_name,

            "Optimization Applicable": True,

            "Baseline CV Score": baseline_cv_score,

            "Optimized CV Score": optimized_cv_score,

            "CV Improvement": cv_improvement,

            "Best Parameters": best_params,

            "Baseline Test Metrics": baseline_test_metrics,

            "Optimized Test Metrics": optimized_test_metrics,

            "Selected Model": selected_model,

            "Selection Reason": selection_reason,

            "Selected Test Metrics": selected_metrics,

            "Best Model": best_pipeline,

            "Applied Interventions": self.applied_interventions,

            "Shared Split Used": self.shared_split is not None,

            "Training Rows": len(self.X_train),

            "Testing Rows": len(self.X_test)
        }

        print("\n========== OPTIMIZATION RESULTS ==========")

        print(
            f"Algorithm: {model_name}"
        )

        print(
            f"Selected Model: {selected_model}"
        )

        print(
            f"CV Improvement: {cv_improvement:.4f}"
        )

        print(
            "=========================================="
        )

        return result

    # =====================================================
    # BACKWARD COMPATIBILITY WITH DASHBOARD
    # =====================================================

    def optimize_model(self, model_name):

        """
        Compatibility method used by dashboard.py.
        Delegates optimization to the optimize() method.
        """

        return self.optimize(model_name)