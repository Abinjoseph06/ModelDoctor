
import logging
import warnings

import optuna
import pandas as pd
import numpy as np

from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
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


logger = logging.getLogger("ModelDoctor")


# =========================================================
# BOOLEAN CONVERTER
# =========================================================

class BooleanToInteger(BaseEstimator, TransformerMixin):

    """
    Converts Boolean values into numerical 0 and 1.

    Handles:
    - True / False
    - NumPy Boolean values
    - Pandas nullable Boolean values
    - Missing Boolean values
    """

    def fit(self, X, y=None):

        return self

    def transform(self, X):

        X = np.asarray(X)

        result = np.zeros(
            X.shape,
            dtype=np.float64
        )

        for row in range(X.shape[0]):

            for col in range(X.shape[1]):

                value = X[row, col]

                if pd.isna(value):

                    result[row, col] = np.nan

                elif isinstance(value, (bool, np.bool_)):

                    result[row, col] = int(value)

                else:

                    result[row, col] = float(value)

        return result


# =========================================================
# IQR OUTLIER CLIPPER
# =========================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):

        self.factor = factor

    def fit(self, X, y=None):

        X = np.asarray(
            X,
            dtype=float
        )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                RuntimeWarning
            )

            self.q1_ = np.nanpercentile(
                X,
                25,
                axis=0
            )

            self.q3_ = np.nanpercentile(
                X,
                75,
                axis=0
            )

        self.q1_ = np.nan_to_num(
            self.q1_,
            nan=0.0
        )

        self.q3_ = np.nan_to_num(
            self.q3_,
            nan=0.0
        )

        iqr = self.q3_ - self.q1_

        self.lower_ = self.q1_ - self.factor * iqr

        self.upper_ = self.q3_ + self.factor * iqr

        return self

    def transform(self, X):

        X = np.asarray(
            X,
            dtype=float
        )

        X = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        return np.clip(
            X,
            self.lower_,
            self.upper_
        )


# =========================================================
# DATETIME FEATURE EXTRACTOR
# =========================================================

class DateTimeFeatureExtractor(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        X = pd.DataFrame(X).copy()

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        X = pd.DataFrame(X).copy()

        output = []

        for column in X.columns:

            values = pd.to_datetime(
                X[column],
                errors="coerce",
                utc=True
            )

            features = pd.DataFrame({

                "year": values.dt.year,

                "month": values.dt.month,

                "day": values.dt.day,

                "dayofweek": values.dt.dayofweek,

                "hour": values.dt.hour,

                "minute": values.dt.minute,

                "second": values.dt.second

            })

            output.append(
                features.to_numpy(
                    dtype=float
                )
            )

        if not output:

            return np.empty(
                (len(X), 0),
                dtype=float
            )

        return np.hstack(output)


# =========================================================
# TEXT COLUMN FLATTENER
# =========================================================

class TextColumnFlattener(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        return self

    def transform(self, X):

        X = pd.DataFrame(X)

        values = X.iloc[:, 0]

        values = values.fillna("").astype(str)

        return values.to_numpy()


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

        logger.info(
            "Initializing Optimization Engine."
        )

        self.dataframe = dataframe.copy()

        self.target_column = target_column

        self.task_type = task_type.lower()

        self.n_trials = n_trials

        self.random_state = random_state

        self.intervention_config = (
            intervention_config or {}
        )

        # -------------------------------------------------
        # VALIDATE DATASET
        # -------------------------------------------------

        if target_column not in self.dataframe.columns:

            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        if self.task_type not in [
            "classification",
            "regression"
        ]:

            raise ValueError(
                "task_type must be classification or regression."
            )

        if self.dataframe[target_column].isnull().any():

            raise ValueError(
                "Target column contains missing values."
            )

        # -------------------------------------------------
        # SHARED TRAIN / TEST SPLIT
        # -------------------------------------------------

        if shared_split is not None:

            self.shared_split = shared_split

            if isinstance(shared_split, dict):

                self.X_train = shared_split[
                    "X_train"
                ].copy()

                self.X_test = shared_split[
                    "X_test"
                ].copy()

                self.y_train = shared_split[
                    "y_train"
                ].copy()

                self.y_test = shared_split[
                    "y_test"
                ].copy()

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

        logger.info(
            "Training rows: %d | Testing rows: %d",
            len(self.X_train),
            len(self.X_test)
        )

        # -------------------------------------------------
        # VALIDATE TARGET
        # -------------------------------------------------

        if self.y_train.nunique() < 2:

            raise ValueError(
                "Training target must contain at least two unique values."
            )

        if self.task_type == "regression":

            if not pd.api.types.is_numeric_dtype(
                self.y_train
            ):

                raise ValueError(
                    "Regression requires a numeric target column."
                )

        # -------------------------------------------------
        # APPLY INTERVENTIONS
        # -------------------------------------------------

        self._apply_interventions()

        # -------------------------------------------------
        # DETECT FEATURE TYPES
        # -------------------------------------------------

        self._detect_feature_types()

        # -------------------------------------------------
        # BUILD PREPROCESSOR
        # -------------------------------------------------

        self.preprocessor = self._build_preprocessor()

        # -------------------------------------------------
        # CROSS VALIDATION
        # -------------------------------------------------

        if self.task_type == "classification":

            smallest_class = self.y_train.value_counts().min()

            self.n_splits = min(
                5,
                int(smallest_class)
            )

            if self.n_splits < 2:

                raise ValueError(
                    "Not enough samples for classification cross-validation."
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
                    "Not enough samples for regression cross-validation."
                )

            self.cv = KFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=self.random_state
            )

            self.scoring = "neg_root_mean_squared_error"

        # -------------------------------------------------
        # OVERSAMPLING
        # -------------------------------------------------

        self.use_oversampling = (
            self.task_type == "classification"
            and self.intervention_config.get(
                "handle_imbalance",
                False
            )
        )

        self.applied_interventions["Oversampling"] = (
            self.use_oversampling
        )

        self.max_neighbors = max(
            1,
            len(self.X_train) - int(
                np.ceil(
                    len(self.X_train) / self.n_splits
                )
            )
        )

        logger.info(
            "Feature detection completed | Numeric: %d | "
            "Categorical: %d | Boolean: %d | "
            "Datetime: %d | Text: %d",
            len(self.numeric_features),
            len(self.categorical_features),
            len(self.boolean_features),
            len(self.datetime_features),
            len(self.text_features)
        )

        logger.info(
            "Optimization Engine initialized successfully."
        )

    # =====================================================
    # APPLY INTERVENTIONS
    # =====================================================

    def _apply_interventions(self):

        logger.info(
            "Applying training interventions."
        )

        if self.intervention_config.get(
            "remove_duplicates",
            False
        ):

            original_rows = len(self.X_train)

            combined = self.X_train.copy()

            combined[self.target_column] = self.y_train

            combined = combined.drop_duplicates()

            self.y_train = combined[
                self.target_column
            ]

            self.X_train = combined.drop(
                columns=[self.target_column]
            )

            logger.info(
                "Duplicates removed: %d",
                original_rows - len(self.X_train)
            )

        constant_columns = []

        if self.intervention_config.get(
            "remove_constant_features",
            False
        ):

            constant_columns = [

                column

                for column in self.X_train.columns

                if self.X_train[column].nunique(
                    dropna=False
                ) <= 1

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

            "Oversampling": False

        }

    # =====================================================
    # DETECT FEATURE TYPES
    # =====================================================

    def _detect_feature_types(self):

        self.numeric_features = []

        self.categorical_features = []

        self.boolean_features = []

        self.datetime_features = []

        self.text_features = []

        for column in self.X_train.columns:

            series = self.X_train[column]

            dtype = series.dtype

            # ---------------------------------------------
            # BOOLEAN
            # ---------------------------------------------

            if pd.api.types.is_bool_dtype(dtype):

                self.boolean_features.append(column)

                continue

            # ---------------------------------------------
            # DATETIME
            # ---------------------------------------------

            if pd.api.types.is_datetime64_any_dtype(dtype):

                self.datetime_features.append(column)

                continue

            # ---------------------------------------------
            # NUMERIC
            # ---------------------------------------------

            if pd.api.types.is_numeric_dtype(dtype):

                self.numeric_features.append(column)

                continue

            non_missing = series.dropna()

            # ---------------------------------------------
            # STRING DATETIME DETECTION
            # ---------------------------------------------

            if len(non_missing) >= 2:

                sample = non_missing.astype(str).head(100)

                parsed = pd.to_datetime(
                    sample,
                    errors="coerce",
                    utc=True
                )

                valid_ratio = parsed.notna().mean()

                if valid_ratio >= 0.80:

                    self.datetime_features.append(column)

                    continue

            # ---------------------------------------------
            # TEXT DETECTION
            # ---------------------------------------------

            if len(non_missing) > 0:

                string_values = non_missing.astype(str)

                average_length = string_values.str.len().mean()

                unique_count = string_values.nunique()

                unique_ratio = (
                    unique_count / len(string_values)
                )

                is_high_cardinality = (
                    unique_count > 50
                    and unique_ratio > 0.20
                )

                is_long_text = average_length > 30

                if is_high_cardinality or is_long_text:

                    self.text_features.append(column)

                    continue

            # ---------------------------------------------
            # CATEGORICAL
            # ---------------------------------------------

            self.categorical_features.append(column)

    # =====================================================
    # BUILD PREPROCESSOR
    # =====================================================

    def _build_preprocessor(self):

        transformers = []

        # -------------------------------------------------
        # NUMERIC
        # -------------------------------------------------

        if self.numeric_features:

            numeric_steps = [

                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                )

            ]

            if self.intervention_config.get(
                "clip_outliers",
                False
            ):

                numeric_steps.append(
                    (
                        "iqr_clipper",
                        IQRClipper()
                    )
                )

            numeric_steps.append(
                (
                    "scaler",
                    StandardScaler()
                )
            )

            transformers.append(
                (
                    "numeric",
                    Pipeline(numeric_steps),
                    self.numeric_features
                )
            )

        # -------------------------------------------------
        # CATEGORICAL
        # -------------------------------------------------

        if self.categorical_features:

            categorical_pipeline = Pipeline(
                steps=[

                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value="__MISSING__",
                            keep_empty_features=True
                        )
                    ),

                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        )
                    )

                ]
            )

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    self.categorical_features
                )
            )

        # -------------------------------------------------
        # BOOLEAN
        # -------------------------------------------------

        if self.boolean_features:

            boolean_pipeline = Pipeline(
                steps=[

                    (
                        "converter",
                        BooleanToInteger()
                    ),

                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value=0,
                            keep_empty_features=True
                        )
                    ),

                    (
                        "scaler",
                        StandardScaler()
                    )

                ]
            )

            transformers.append(
                (
                    "boolean",
                    boolean_pipeline,
                    self.boolean_features
                )
            )

        # -------------------------------------------------
        # DATETIME
        # -------------------------------------------------

        if self.datetime_features:

            datetime_pipeline = Pipeline(
                steps=[

                    (
                        "extractor",
                        DateTimeFeatureExtractor()
                    ),

                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True
                        )
                    ),

                    (
                        "scaler",
                        StandardScaler()
                    )

                ]
            )

            transformers.append(
                (
                    "datetime",
                    datetime_pipeline,
                    self.datetime_features
                )
            )

        # -------------------------------------------------
        # TEXT
        # -------------------------------------------------

        if self.text_features:

            text_pipeline = Pipeline(
                steps=[

                    (
                        "flatten",
                        TextColumnFlattener()
                    ),

                    (
                        "tfidf",
                        TfidfVectorizer(
                            max_features=300,
                            ngram_range=(1, 2),
                            min_df=1
                        )
                    )

                ]
            )

            transformers.append(
                (
                    "text",
                    text_pipeline,
                    self.text_features
                )
            )

        if not transformers:

            raise ValueError(
                "No usable feature columns were found."
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.3
        )

    # =====================================================
    # BUILD MODEL
    # =====================================================

    def _build_model(self, model_name, trial=None):

        if self.task_type == "regression":

            if model_name == "Random Forest":

                model_name = "Random Forest Regressor"

        if self.task_type == "classification":

            if model_name == "Logistic Regression":

                C = (
                    trial.suggest_float(
                        "C", 0.001, 100, log=True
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
                        "max_depth", 2, 30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split", 2, 20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf", 1, 10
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
                        "n_estimators", 50, 400
                    )
                    if trial else 100
                )

                max_depth = (
                    trial.suggest_int(
                        "max_depth", 3, 30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split", 2, 20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf", 1, 10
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
                        "C", 0.001, 100, log=True
                    )
                    if trial else 1.0
                )

                kernel = (
                    trial.suggest_categorical(
                        "kernel", ["linear", "rbf"]
                    )
                    if trial else "rbf"
                )

                gamma = (
                    trial.suggest_categorical(
                        "gamma", ["scale", "auto"]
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
                    trial.suggest_int("p", 1, 2)
                    if trial else 2
                )

                return KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    p=p
                )

        else:

            if model_name == "Linear Regression":

                return LinearRegression()

            elif model_name == "Ridge Regression":

                alpha = (
                    trial.suggest_float(
                        "alpha", 0.0001, 100, log=True
                    )
                    if trial else 1.0
                )

                return Ridge(alpha=alpha)

            elif model_name == "Lasso Regression":

                alpha = (
                    trial.suggest_float(
                        "alpha", 0.0001, 10, log=True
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
                        "max_depth", 2, 30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split", 2, 20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf", 1, 10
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
                        "n_estimators", 50, 400
                    )
                    if trial else 100
                )

                max_depth = (
                    trial.suggest_int(
                        "max_depth", 3, 30
                    )
                    if trial else None
                )

                min_samples_split = (
                    trial.suggest_int(
                        "min_samples_split", 2, 20
                    )
                    if trial else 2
                )

                min_samples_leaf = (
                    trial.suggest_int(
                        "min_samples_leaf", 1, 10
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
                        "C", 0.01, 100, log=True
                    )
                    if trial else 1.0
                )

                epsilon = (
                    trial.suggest_float(
                        "epsilon", 0.01, 1.0
                    )
                    if trial else 0.1
                )

                kernel = (
                    trial.suggest_categorical(
                        "kernel", ["linear", "rbf"]
                    )
                    if trial else "rbf"
                )

                gamma = (
                    trial.suggest_categorical(
                        "gamma", ["scale", "auto"]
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
    # BUILD PIPELINE
    # =====================================================

    def _build_pipeline(self, model_name, trial=None):

        model = self._build_model(
            model_name,
            trial
        )

        steps = [

            (
                "preprocessor",
                clone(self.preprocessor)
            )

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

    def _cross_validate_model(
        self,
        model_name,
        trial=None
    ):

        logger.info(
            "Cross-validation started: %s",
            model_name
        )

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

        mean_score = float(
            np.mean(scores)
        )

        logger.info(
            "Cross-validation completed. Score: %.4f",
            mean_score
        )

        return mean_score

    # =====================================================
    # TEST EVALUATION
    # =====================================================

    def _evaluate_model(
        self,
        model_name,
        trial=None
    ):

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
    # OPTUNA OPTIMIZATION
    # =====================================================

    def optimize(self, model_name):

        logger.info(
            "========== MODELDOCTOR OPTIMIZATION STARTED =========="
        )

        logger.info(
            "Model: %s | Task: %s | Trials: %d",
            model_name,
            self.task_type,
            self.n_trials
        )

        # -------------------------------------------------
        # BASELINE
        # -------------------------------------------------

        baseline_cv_score = self._cross_validate_model(
            model_name
        )

        baseline_test_metrics, baseline_pipeline = (
            self._evaluate_model(model_name)
        )

        logger.info(
            "Baseline CV score: %.4f",
            baseline_cv_score
        )

        # -------------------------------------------------
        # LINEAR REGRESSION
        # -------------------------------------------------

        if (
            self.task_type == "regression"
            and model_name == "Linear Regression"
        ):

            return {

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
                    "hyperparameters to optimize."
                ),

                "Selected Test Metrics": baseline_test_metrics,

                "Best Model": baseline_pipeline,

                "Applied Interventions": self.applied_interventions,

                "Shared Split Used": self.shared_split is not None,

                "Training Rows": len(self.X_train),

                "Testing Rows": len(self.X_test)

            }

        # -------------------------------------------------
        # OBJECTIVE
        # -------------------------------------------------

        def objective(trial):

            return self._cross_validate_model(
                model_name,
                trial
            )

        # -------------------------------------------------
        # OPTUNA STUDY
        # -------------------------------------------------

        sampler = optuna.samplers.TPESampler(
            seed=self.random_state
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler
        )

        logger.info(
            "Starting Optuna trials."
        )

        study.optimize(
            objective,
            n_trials=self.n_trials
        )

        best_params = study.best_params

        optimized_cv_score = float(
            study.best_value
        )

        # -------------------------------------------------
        # OPTIMIZED MODEL
        # -------------------------------------------------

        optimized_test_metrics, optimized_pipeline = (
            self._evaluate_model(
                model_name,
                study.best_trial
            )
        )

        # -------------------------------------------------
        # MODEL SELECTION
        # -------------------------------------------------

        if optimized_cv_score > baseline_cv_score:

            selected_model = "Optimized Model"

            selected_metrics = optimized_test_metrics

            best_pipeline = optimized_pipeline

            selection_reason = (
                "Optimized model achieved a better "
                "cross-validation score."
            )

        else:

            selected_model = "Baseline Model"

            selected_metrics = baseline_test_metrics

            best_pipeline = baseline_pipeline

            selection_reason = (
                "Baseline model achieved an equal or better "
                "cross-validation score."
            )

        # -------------------------------------------------
        # IMPROVEMENT
        # -------------------------------------------------

        cv_improvement = (
            optimized_cv_score - baseline_cv_score
        )

        # -------------------------------------------------
        # RESULT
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

        logger.info(
            "========== OPTIMIZATION RESULTS =========="
        )

        logger.info(
            "Selected model: %s",
            selected_model
        )

        logger.info(
            "Baseline CV: %.4f | Optimized CV: %.4f",
            baseline_cv_score,
            optimized_cv_score
        )

        logger.info(
            "CV improvement: %.4f",
            cv_improvement
        )

        logger.info(
            "========== OPTIMIZATION COMPLETED =========="
        )

        return result

    # =====================================================
    # DASHBOARD BACKWARD COMPATIBILITY
    # =====================================================

    def optimize_model(self, model_name):

        return self.optimize(model_name)
