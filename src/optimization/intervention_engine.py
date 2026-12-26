import logging

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import (
    StratifiedKFold,
    KFold,
    cross_val_score
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

from src.optimization.data_splitter import SharedDataSplitter


logger = logging.getLogger("ModelDoctor")


# =========================================================
# IQR OUTLIER CLIPPING TRANSFORMER
# =========================================================

class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):

        X = np.asarray(X, dtype=float)

        self.lower_bounds_ = np.nanpercentile(
            X, 25, axis=0
        )

        self.upper_bounds_ = np.nanpercentile(
            X, 75, axis=0
        )

        iqr = self.upper_bounds_ - self.lower_bounds_

        self.lower_bounds_ = (
            self.lower_bounds_ - self.factor * iqr
        )

        self.upper_bounds_ = (
            self.upper_bounds_ + self.factor * iqr
        )

        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return np.clip(
            X,
            self.lower_bounds_,
            self.upper_bounds_
        )


# =========================================================
# DATETIME FEATURE EXTRACTOR
# =========================================================

class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        dataframe = pd.DataFrame(X)

        extracted_features = []

        for column in dataframe.columns:

            dates = pd.to_datetime(
                dataframe[column],
                errors="coerce",
                utc=True
            )

            extracted_features.extend([

                dates.dt.year.to_numpy(dtype=float),

                dates.dt.month.to_numpy(dtype=float),

                dates.dt.day.to_numpy(dtype=float),

                dates.dt.dayofweek.to_numpy(dtype=float),

                dates.dt.dayofyear.to_numpy(dtype=float),

                dates.dt.hour.to_numpy(dtype=float),

                dates.dt.minute.to_numpy(dtype=float),

                dates.dt.second.to_numpy(dtype=float),

                dates.dt.quarter.to_numpy(dtype=float),

                dates.dt.is_month_start.astype(float).to_numpy(),

                dates.dt.is_month_end.astype(float).to_numpy(),

                (dates.dt.dayofweek >= 5).astype(float).to_numpy()

            ])

        if not extracted_features:

            return np.empty((len(dataframe), 0))

        return np.column_stack(extracted_features)


# =========================================================
# TEXT NORMALIZER
# =========================================================

class TextNormalizer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        dataframe = pd.DataFrame(X)

        text = dataframe.iloc[:, 0]

        return (
            text.fillna("")
            .astype(str)
            .to_numpy()
        )

# =========================================================
# BOOLEAN TO NUMERIC CONVERTER
# =========================================================

class BooleanToNumericTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        dataframe = pd.DataFrame(X)

        dataframe = dataframe.apply(
            pd.to_numeric,
            errors="coerce"
        )

        return dataframe.to_numpy(
            dtype=np.float64,
            na_value=np.nan
        )
# =========================================================
# INTERVENTION ENGINE
# =========================================================

class InterventionEngine:

    def __init__(
        self,
        dataframe,
        target_column,
        task_type="auto",
        random_state=42,
        test_size=0.2
    ):

        logger.info("=" * 60)
        logger.info("INITIALIZING INTERVENTION ENGINE")
        logger.info("=" * 60)

        self.df = dataframe.copy()

        self.target_column = target_column
        self.task_type = task_type
        self.random_state = random_state
        self.test_size = test_size

        if target_column not in self.df.columns:

            raise ValueError(
                "Target column does not exist."
            )

        self.df = self.df.dropna(
            subset=[target_column]
        ).copy()

        if self.df.empty:

            raise ValueError(
                "No usable rows remain."
            )

        if self.task_type == "auto":

            self.task_type = self.detect_task_type()

        if self.task_type not in [
            "classification",
            "regression"
        ]:

            raise ValueError(
                "Invalid task type."
            )

        logger.info("Target: %s", target_column)
        logger.info("Task: %s", self.task_type)
        logger.info("Dataset shape: %s", self.df.shape)

        logger.info(
            "Creating shared train/test split."
        )

        self.splitter = SharedDataSplitter(
            dataframe=self.df,
            target_column=self.target_column,
            task_type=self.task_type,
            test_size=self.test_size,
            random_state=self.random_state
        )

        self.shared_split = self.splitter.create_split()

        self.X_train = self.shared_split["X_train"].copy()
        self.X_test = self.shared_split["X_test"].copy()

        self.y_train = self.shared_split["y_train"].copy()
        self.y_test = self.shared_split["y_test"].copy()

        logger.info(
            "Shared split created. Training rows: %s | Testing rows: %s",
            len(self.X_train),
            len(self.X_test)
        )

        logger.info(
            "Intervention engine initialized successfully."
        )

    # =====================================================
    # 1. TASK DETECTION
    # =====================================================

    def detect_task_type(self):

        target = self.df[self.target_column]

        if (
            pd.api.types.is_object_dtype(target)
            or pd.api.types.is_string_dtype(target)
            or pd.api.types.is_bool_dtype(target)
            or target.nunique() <= 20
        ):

            return "classification"

        return "regression"

    # =====================================================
    # 2. MODEL CREATION
    # =====================================================

    def get_model(self):

        if self.task_type == "classification":

            return RandomForestClassifier(
                n_estimators=150,
                random_state=self.random_state,
                class_weight="balanced"
            )

        return RandomForestRegressor(
            n_estimators=150,
            random_state=self.random_state
        )

    # =====================================================
    # 3. AUTOMATIC FEATURE TYPE DETECTION
    # =====================================================

    def detect_feature_types(self, X):

        numeric = []
        categorical = []
        boolean = []
        datetime = []
        text = []
        identifier = []

        for column in X.columns:

            series = X[column]

            name = str(column).lower()

            # -----------------------------------------
            # IDENTIFIER DETECTION
            # -----------------------------------------

            id_keywords = [
                "id",
                "uuid",
                "identifier",
                "record_number",
                "serial_number"
            ]

            name_is_identifier = (
                name in id_keywords
                or name.endswith("_id")
                or name.startswith("id_")
            )

            unique_ratio = (
                series.nunique(dropna=True)
                / max(series.notna().sum(), 1)
            )

            looks_like_identifier = (
                name_is_identifier
                or (
                    unique_ratio >= 0.98
                    and len(series) >= 50
                    and not pd.api.types.is_datetime64_any_dtype(series)
                )
            )

            if looks_like_identifier:

                identifier.append(column)

                continue

            # -----------------------------------------
            # BOOLEAN
            # -----------------------------------------

            if pd.api.types.is_bool_dtype(series):

                boolean.append(column)

                continue

            # -----------------------------------------
            # NUMERIC
            # -----------------------------------------

            if pd.api.types.is_numeric_dtype(series):

                numeric.append(column)

                continue

            # -----------------------------------------
            # DATETIME
            # -----------------------------------------

            if pd.api.types.is_datetime64_any_dtype(series):

                datetime.append(column)

                continue

            non_null = series.dropna()

            if non_null.empty:

                categorical.append(column)

                continue

            sample = non_null.astype(str).head(1000)

            name_suggests_date = any(
                keyword in name
                for keyword in [
                    "date",
                    "time",
                    "timestamp",
                    "datetime"
                ]
            )

            has_date_pattern = (
                sample.str.contains(
                    r"[-/:T]",
                    regex=True
                ).mean() >= 0.5
            )

            has_month_name = (
                sample.str.contains(
                    r"[A-Za-z]{3,}",
                    regex=True
                ).mean() >= 0.5
            )

            date_candidate = (
                name_suggests_date
                or has_date_pattern
                or has_month_name
            )

            if date_candidate:

                parsed = pd.to_datetime(
                    sample,
                    errors="coerce",
                    utc=True
                )

                if parsed.notna().mean() >= 0.80:

                    datetime.append(column)

                    continue

            # -----------------------------------------
            # TEXT VS CATEGORICAL
            # -----------------------------------------

            average_length = sample.str.len().mean()

            unique_values = non_null.nunique()

            if (
                average_length >= 30
                or (
                    average_length >= 15
                    and unique_values > 20
                )
            ):

                text.append(column)

            else:

                categorical.append(column)

        logger.info(
            "Detected feature types | Numeric: %s | Categorical: %s | Boolean: %s | Datetime: %s | Text: %s | Identifier: %s",
            len(numeric),
            len(categorical),
            len(boolean),
            len(datetime),
            len(text),
            len(identifier)
        )

        return {

            "numeric": numeric,

            "categorical": categorical,

            "boolean": boolean,

            "datetime": datetime,

            "text": text,

            "identifier": identifier

        }

    # =====================================================
    # 4. CROSS-VALIDATION CONFIGURATION
    # =====================================================

    def get_cv_splitter(self, y):

        if self.task_type == "classification":

            minimum_class_count = int(
                y.value_counts().min()
            )

            if minimum_class_count < 2:

                raise ValueError(
                    "Each class needs at least two samples "
                    "for cross-validation."
                )

            folds = min(5, minimum_class_count)

            return StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_state
            )

        folds = min(5, len(y))

        if folds < 2:

            raise ValueError(
                "Insufficient samples for cross-validation."
            )

        return KFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.random_state
        )

    def get_scoring(self):

        if self.task_type == "classification":

            return "f1_weighted"

        return "neg_root_mean_squared_error"

    def convert_cv_score(self, score):

        if self.task_type == "regression":

            return -score

        return score

    def evaluate_cv(self, pipeline, X, y):

        cv = self.get_cv_splitter(y)

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=self.get_scoring(),
            error_score="raise"
        )

        return self.convert_cv_score(
            scores.mean()
        )

    # =====================================================
    # 5. UNIVERSAL PREPROCESSING PIPELINE
    # =====================================================

    def create_pipeline(
        self,
        X,
        imputation_strategy="median",
        clip_outliers=False
    ):

        logger.info(
            "Building universal preprocessing pipeline."
        )

        feature_types = self.detect_feature_types(X)

        transformers = []

        # ---------------------------------------------
        # NUMERICAL FEATURES
        # ---------------------------------------------

        numeric_columns = feature_types["numeric"]

        if numeric_columns:

            numeric_steps = [

                (
                    "imputer",
                    SimpleImputer(
                        strategy=imputation_strategy,
                        keep_empty_features=True
                    )
                )

            ]

            if clip_outliers:

                numeric_steps.append(
                    (
                        "outlier_clipper",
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
                    numeric_columns
                )
            )

                # ---------------------------------------------
        # BOOLEAN FEATURES
        # ---------------------------------------------

        boolean_columns = feature_types["boolean"]

        if boolean_columns:

            boolean_pipeline = Pipeline([

                (
                    "boolean_converter",
                    BooleanToNumericTransformer()
                ),

                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent",
                        keep_empty_features=True
                    )
                ),

                (
                    "scaler",
                    StandardScaler()
                )

            ])

            transformers.append(
                (
                    "boolean",
                    boolean_pipeline,
                    boolean_columns
                )
            )
        # ---------------------------------------------
        # CATEGORICAL FEATURES
        # ---------------------------------------------

        categorical_columns = feature_types["categorical"]

        if categorical_columns:

            categorical_pipeline = Pipeline([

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

            ])

            transformers.append(
                (
                    "categorical",
                    categorical_pipeline,
                    categorical_columns
                )
            )

        # ---------------------------------------------
        # DATETIME FEATURES
        # ---------------------------------------------

        datetime_columns = feature_types["datetime"]

        if datetime_columns:

            datetime_pipeline = Pipeline([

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

            ])

            transformers.append(
                (
                    "datetime",
                    datetime_pipeline,
                    datetime_columns
                )
            )

        # ---------------------------------------------
        # TEXT FEATURES
        # ---------------------------------------------

        text_columns = feature_types["text"]

        for index, column in enumerate(text_columns):

            text_pipeline = Pipeline([

                (
                    "normalizer",
                    TextNormalizer()
                ),

                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=1000,
                        ngram_range=(1, 2),
                        sublinear_tf=True
                    )
                )

            ])

            transformers.append(
                (
                    f"text_{index}",
                    text_pipeline,
                    [column]
                )
            )

        # ---------------------------------------------
        # IDENTIFIER FEATURES
        # ---------------------------------------------

        if feature_types["identifier"]:

            logger.warning(
                "Identifier columns excluded: %s",
                feature_types["identifier"]
            )

        if not transformers:

            raise ValueError(
                "No usable feature columns found."
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        return Pipeline([

            (
                "preprocessor",
                preprocessor
            ),

            (
                "model",
                self.get_model()
            )

        ])

    # =====================================================
    # 6. TEST METRICS
    # =====================================================

    def calculate_metrics(self, y_test, predictions):

        if self.task_type == "classification":

            return {

                "Test F1": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ),

                "Test Accuracy": accuracy_score(
                    y_test,
                    predictions
                )

            }

        return {

            "Test RMSE": np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions
                )
            ),

            "Test MAE": mean_absolute_error(
                y_test,
                predictions
            ),

            "Test R2": (
                r2_score(y_test, predictions)
                if len(y_test) >= 2
                else np.nan
            )

        }

    def get_primary_test_score(self, metrics):

        if self.task_type == "classification":

            return metrics["Test F1"]

        return metrics["Test RMSE"]

    def calculate_improvement(self, baseline, treated):

        if self.task_type == "classification":

            return treated - baseline

        return baseline - treated

    # =====================================================
    # 7. MISSING VALUE INTERVENTION
    # =====================================================

    def evaluate_missing_value_interventions(self):

        logger.info(
            "STARTING MISSING VALUE INTERVENTION"
        )

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        if len(X_train) < 10:

            raise ValueError(
                "Insufficient training samples."
            )

        strategies = [
            "median",
            "mean",
            "most_frequent"
        ]

        results = []

        for strategy in strategies:

            logger.info(
                "Evaluating missing-value strategy: %s",
                strategy
            )

            try:

                pipeline = self.create_pipeline(
                    X_train,
                    imputation_strategy=strategy
                )

                cv_score = self.evaluate_cv(
                    pipeline,
                    X_train,
                    y_train
                )

                pipeline.fit(
                    X_train,
                    y_train
                )

                predictions = pipeline.predict(
                    X_test
                )

                metrics = self.calculate_metrics(
                    y_test,
                    predictions
                )

                results.append({

                    "Intervention": strategy,

                    "CV Score": cv_score,

                    **metrics,

                    "Status": "Successful"

                })

                logger.info(
                    "Missing-value strategy %s completed. CV score: %.4f",
                    strategy,
                    cv_score
                )

            except Exception as error:

                logger.exception(
                    "Missing-value strategy %s failed.",
                    strategy
                )

                results.append({

                    "Intervention": strategy,

                    "CV Score": np.nan,

                    "Status": f"Failed: {error}"

                })

        results_df = pd.DataFrame(results)

        successful = results_df[
            results_df["Status"] == "Successful"
        ]

        if successful.empty:

            raise RuntimeError(
                "All missing-value interventions failed."
            )

        if self.task_type == "classification":

            best_index = successful[
                "CV Score"
            ].idxmax()

        else:

            best_index = successful[
                "CV Score"
            ].idxmin()

        selected = successful.loc[best_index]

        baseline_rows = successful[
            successful["Intervention"] == "median"
        ]

        if baseline_rows.empty:

            raise RuntimeError(
                "Baseline median intervention failed."
            )

        baseline = baseline_rows.iloc[0]

        metric_name = (
            "Test F1"
            if self.task_type == "classification"
            else "Test RMSE"
        )

        baseline_test = baseline[metric_name]

        selected_test = selected[metric_name]

        test_improvement = self.calculate_improvement(
            baseline_test,
            selected_test
        )

        cv_improvement = self.calculate_improvement(
            baseline["CV Score"],
            selected["CV Score"]
        )

        improvement_percentage = (
            test_improvement / abs(baseline_test) * 100
            if baseline_test != 0 else 0
        )

        logger.info(
            "Selected imputation strategy: %s",
            selected["Intervention"]
        )

        return {

            "task_type": self.task_type,

            "results": results_df,

            "best_intervention": selected["Intervention"],

            "best_cv_score": selected["CV Score"],

            "baseline_cv_score": baseline["CV Score"],

            "cv_improvement": cv_improvement,

            "baseline_test_score": baseline_test,

            "selected_test_score": selected_test,

            "test_improvement": test_improvement,

            "improvement_percentage": improvement_percentage,

            "metric_name": metric_name,

            "intervention_improved": cv_improvement > 0

        }

    # =====================================================
    # 8. OUTLIER INTERVENTION
    # =====================================================

    def evaluate_outlier_interventions(self):

        logger.info(
            "STARTING OUTLIER INTERVENTION"
        )

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        numerical_columns = X_train.select_dtypes(
            include=np.number
        ).columns.tolist()

        if not numerical_columns:

            raise ValueError(
                "No numerical features available."
            )

        strategies = [
            ("Baseline", False),
            ("IQR Clipping", True)
        ]

        results = []

        for name, apply_clipping in strategies:

            logger.info(
                "Evaluating outlier strategy: %s",
                name
            )

            try:

                pipeline = self.create_pipeline(
                    X_train,
                    imputation_strategy="median",
                    clip_outliers=apply_clipping
                )

                cv_score = self.evaluate_cv(
                    pipeline,
                    X_train,
                    y_train
                )

                pipeline.fit(
                    X_train,
                    y_train
                )

                predictions = pipeline.predict(
                    X_test
                )

                metrics = self.calculate_metrics(
                    y_test,
                    predictions
                )

                results.append({

                    "Intervention": name,

                    "CV Score": cv_score,

                    **metrics,

                    "Status": "Successful"

                })

                logger.info(
                    "Outlier strategy %s completed.",
                    name
                )

            except Exception as error:

                logger.exception(
                    "Outlier strategy %s failed.",
                    name
                )

                results.append({

                    "Intervention": name,

                    "CV Score": np.nan,

                    "Status": f"Failed: {error}"

                })

        results_df = pd.DataFrame(results)

        successful = results_df[
            results_df["Status"] == "Successful"
        ]

        if len(successful) != 2:

            raise RuntimeError(
                "Could not evaluate both outlier strategies."
            )

        baseline = successful[
            successful["Intervention"] == "Baseline"
        ].iloc[0]

        treated = successful[
            successful["Intervention"] == "IQR Clipping"
        ].iloc[0]

        baseline_test = self.get_primary_test_score(
            baseline
        )

        treated_test = self.get_primary_test_score(
            treated
        )

        cv_improvement = self.calculate_improvement(
            baseline["CV Score"],
            treated["CV Score"]
        )

        test_improvement = self.calculate_improvement(
            baseline_test,
            treated_test
        )

        logger.info(
            "Outlier intervention completed."
        )

        return {

            "results": results_df,

            "baseline_cv_score": baseline["CV Score"],

            "treated_cv_score": treated["CV Score"],

            "cv_improvement": cv_improvement,

            "baseline_test_score": baseline_test,

            "treated_test_score": treated_test,

            "test_improvement": test_improvement,

            "metric_name": (
                "Test F1"
                if self.task_type == "classification"
                else "Test RMSE"
            ),

            "intervention_improved": cv_improvement > 0

        }

    # =====================================================
    # 9. DUPLICATE RECORD INTERVENTION
    # =====================================================

    def evaluate_duplicate_intervention(self):

        logger.info(
            "STARTING DUPLICATE RECORD INTERVENTION"
        )

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        training_data = X_train.copy()

        training_data[self.target_column] = y_train

        original_rows = len(training_data)

        cleaned_data = training_data.drop_duplicates()

        removed_duplicates = (
            original_rows - len(cleaned_data)
        )

        X_clean = cleaned_data.drop(
            columns=[self.target_column]
        )

        y_clean = cleaned_data[self.target_column]

        if len(X_clean) < 2:

            raise ValueError(
                "Not enough training records after duplicate removal."
            )

        if self.task_type == "classification":

            minimum_count = min(
                y_train.value_counts().min(),
                y_clean.value_counts().min()
            )

            if minimum_count < 2:

                raise ValueError(
                    "Insufficient class samples after duplicate removal."
                )

            folds = min(5, int(minimum_count))

            baseline_cv = StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_state
            )

            treated_cv = StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_state
            )

        else:

            folds = min(
                5,
                len(y_train),
                len(y_clean)
            )

            if folds < 2:

                raise ValueError(
                    "Insufficient samples for cross-validation."
                )

            baseline_cv = KFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_state
            )

            treated_cv = KFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_state
            )

        scoring = self.get_scoring()

        baseline_pipeline = self.create_pipeline(
            X_train,
            "median"
        )

        treated_pipeline = self.create_pipeline(
            X_clean,
            "median"
        )

        baseline_scores = cross_val_score(
            baseline_pipeline,
            X_train,
            y_train,
            cv=baseline_cv,
            scoring=scoring,
            error_score="raise"
        )

        treated_scores = cross_val_score(
            treated_pipeline,
            X_clean,
            y_clean,
            cv=treated_cv,
            scoring=scoring,
            error_score="raise"
        )

        baseline_cv_score = self.convert_cv_score(
            baseline_scores.mean()
        )

        treated_cv_score = self.convert_cv_score(
            treated_scores.mean()
        )

        baseline_pipeline.fit(
            X_train,
            y_train
        )

        treated_pipeline.fit(
            X_clean,
            y_clean
        )

        baseline_predictions = baseline_pipeline.predict(
            X_test
        )

        treated_predictions = treated_pipeline.predict(
            X_test
        )

        baseline_metrics = self.calculate_metrics(
            y_test,
            baseline_predictions
        )

        treated_metrics = self.calculate_metrics(
            y_test,
            treated_predictions
        )

        baseline_test = self.get_primary_test_score(
            baseline_metrics
        )

        treated_test = self.get_primary_test_score(
            treated_metrics
        )

        cv_improvement = self.calculate_improvement(
            baseline_cv_score,
            treated_cv_score
        )

        test_improvement = self.calculate_improvement(
            baseline_test,
            treated_test
        )

        logger.info(
            "Duplicate intervention completed. Removed rows: %s",
            removed_duplicates
        )

        return {

            "task_type": self.task_type,

            "original_training_rows": original_rows,

            "cleaned_training_rows": len(cleaned_data),

            "removed_duplicates": removed_duplicates,

            "baseline_cv_score": baseline_cv_score,

            "treated_cv_score": treated_cv_score,

            "cv_improvement": cv_improvement,

            "baseline_test_score": baseline_test,

            "treated_test_score": treated_test,

            "test_improvement": test_improvement,

            "metric_name": (
                "Test F1"
                if self.task_type == "classification"
                else "Test RMSE"
            ),

            "intervention_improved": cv_improvement > 0

        }

    # =====================================================
    # 10. CONSTANT FEATURE INTERVENTION
    # =====================================================

    def evaluate_constant_feature_intervention(self):

        logger.info(
            "STARTING CONSTANT FEATURE INTERVENTION"
        )

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        constant_features = [

            column

            for column in X_train.columns

            if X_train[column].nunique(
                dropna=True
            ) <= 1

        ]

        X_train_clean = X_train.drop(
            columns=constant_features
        )

        X_test_clean = X_test.drop(
            columns=constant_features
        )

        if X_train_clean.shape[1] == 0:

            raise ValueError(
                "All features are constant or missing."
            )

        baseline_pipeline = self.create_pipeline(
            X_train,
            "median"
        )

        treated_pipeline = self.create_pipeline(
            X_train_clean,
            "median"
        )

        baseline_cv = self.evaluate_cv(
            baseline_pipeline,
            X_train,
            y_train
        )

        treated_cv = self.evaluate_cv(
            treated_pipeline,
            X_train_clean,
            y_train
        )

        baseline_pipeline.fit(
            X_train,
            y_train
        )

        treated_pipeline.fit(
            X_train_clean,
            y_train
        )

        baseline_predictions = baseline_pipeline.predict(
            X_test
        )

        treated_predictions = treated_pipeline.predict(
            X_test_clean
        )

        baseline_metrics = self.calculate_metrics(
            y_test,
            baseline_predictions
        )

        treated_metrics = self.calculate_metrics(
            y_test,
            treated_predictions
        )

        baseline_test = self.get_primary_test_score(
            baseline_metrics
        )

        treated_test = self.get_primary_test_score(
            treated_metrics
        )

        test_improvement = self.calculate_improvement(
            baseline_test,
            treated_test
        )

        cv_improvement = self.calculate_improvement(
            baseline_cv,
            treated_cv
        )

        logger.info(
            "Constant feature intervention completed. Removed: %s",
            constant_features
        )

        return {

            "constant_features": constant_features,

            "constant_feature_count": len(constant_features),

            "original_feature_count": X_train.shape[1],

            "remaining_feature_count": X_train_clean.shape[1],

            "baseline_cv_score": baseline_cv,

            "treated_cv_score": treated_cv,

            "cv_improvement": cv_improvement,

            "baseline_test_metrics": baseline_metrics,

            "treated_test_metrics": treated_metrics,

            "test_improvement": test_improvement,

            "metric": (
                "Test F1"
                if self.task_type == "classification"
                else "Test RMSE"
            ),

            "intervention_improved": cv_improvement > 0

        }

    # =====================================================
    # 11. CLASS IMBALANCE INTERVENTION
    # =====================================================

    def evaluate_class_imbalance_intervention(self):

        logger.info(
            "STARTING CLASS IMBALANCE INTERVENTION"
        )

        if self.task_type != "classification":

            raise ValueError(
                "Class imbalance intervention requires classification."
            )

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        class_counts = y_train.value_counts()

        if len(class_counts) < 2:

            raise ValueError(
                "At least two classes are required."
            )

        minimum_class_count = int(
            class_counts.min()
        )

        if minimum_class_count < 2:

            raise ValueError(
                "The minority class needs at least two "
                "training samples for oversampling."
            )

        # Baseline pipeline.
        baseline_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy="median"
        )

        # Resampling is performed after preprocessing and
        # inside each training fold. The test set is untouched.
        preprocessor = self.create_pipeline(
            X_train,
            imputation_strategy="median"
        ).named_steps["preprocessor"]

        sampling_pipeline = ImbPipeline([

            (
                "preprocessor",
                preprocessor
            ),

            (
                "sampler",
                RandomOverSampler(
                    random_state=self.random_state
                )
            ),

            (
                "model",
                self.get_model()
            )

        ])

        logger.info(
            "Evaluating baseline classification model."
        )

        baseline_cv = self.evaluate_cv(
            baseline_pipeline,
            X_train,
            y_train
        )

        baseline_pipeline.fit(
            X_train,
            y_train
        )

        baseline_predictions = baseline_pipeline.predict(
            X_test
        )

        baseline_metrics = self.calculate_metrics(
            y_test,
            baseline_predictions
        )

        logger.info(
            "Evaluating random oversampling."
        )

        sampling_cv = self.evaluate_cv(
            sampling_pipeline,
            X_train,
            y_train
        )

        sampling_pipeline.fit(
            X_train,
            y_train
        )

        sampling_predictions = sampling_pipeline.predict(
            X_test
        )

        sampling_metrics = self.calculate_metrics(
            y_test,
            sampling_predictions
        )

        baseline_test = baseline_metrics["Test F1"]

        sampling_test = sampling_metrics["Test F1"]

        cv_improvement = sampling_cv - baseline_cv

        test_improvement = sampling_test - baseline_test

        # Obtain the training-only resampled distribution.
        fitted_preprocessor = (
            sampling_pipeline.named_steps["preprocessor"]
        )

        transformed_training_data = (
            fitted_preprocessor.transform(X_train)
        )

        fitted_sampler = clone(
            sampling_pipeline.named_steps["sampler"]
        )

        _, resampled_y = fitted_sampler.fit_resample(
            transformed_training_data,
            y_train
        )

        balanced_distribution = (
            pd.Series(resampled_y)
            .value_counts()
            .to_dict()
        )

        selected_method = (
            "Random Oversampling"
            if cv_improvement > 0
            else "Baseline"
        )

        logger.info(
            "Class imbalance intervention completed. Selected: %s",
            selected_method
        )

        return {

            "original_class_distribution": (
                y_train.value_counts().to_dict()
            ),

            "balanced_class_distribution": (
                balanced_distribution
            ),

            "baseline_cv_score": baseline_cv,

            "smote_cv_score": sampling_cv,

            "cv_improvement": cv_improvement,

            "baseline_test_metrics": baseline_metrics,

            "smote_test_metrics": sampling_metrics,

            "test_improvement": test_improvement,

            "intervention_improved": cv_improvement > 0,

            "selected_method": selected_method

        }

    # =====================================================
    # 12. CV-ONLY INTERVENTION CONFIGURATION
    # =====================================================

    def select_intervention_config(self):

        """
        Select data interventions using training data
        and cross-validation only.

        The test set is never accessed by this method.
        """

        logger.info("=" * 60)
        logger.info("STARTING CV-ONLY INTERVENTION SELECTION")
        logger.info("=" * 60)

        X_train = self.X_train.copy()
        y_train = self.y_train.copy()

        config = {

            "imputation_strategy": "median",

            "clip_outliers": False,

            "remove_duplicates": False,

            "remove_constant_features": False,

            "constant_features": [],

            "resampling": "none",

            "selected_interventions": []

        }

        baseline_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy="median"
        )

        baseline_score = self.evaluate_cv(
            baseline_pipeline,
            X_train,
            y_train
        )

        current_score = baseline_score

        logger.info(
            "Baseline CV score: %.4f",
            baseline_score
        )

        results = [

            {
                "Intervention": "Baseline",
                "CV Score": baseline_score,
                "Selected": True
            }

        ]

        # -------------------------------------------------
        # 1. MISSING VALUE STRATEGY
        # -------------------------------------------------

        logger.info(
            "Evaluating missing-value strategies."
        )

        missing_candidates = [
            "median",
            "mean",
            "most_frequent"
        ]

        missing_results = []

        for strategy in missing_candidates:

            try:

                pipeline = self.create_pipeline(
                    X_train,
                    imputation_strategy=strategy
                )

                score = self.evaluate_cv(
                    pipeline,
                    X_train,
                    y_train
                )

                missing_results.append({

                    "strategy": strategy,

                    "score": score

                })

                logger.info(
                    "Imputation %s CV score: %.4f",
                    strategy,
                    score
                )

            except Exception:

                logger.exception(
                    "Imputation strategy %s failed.",
                    strategy
                )

        if missing_results:

            if self.task_type == "classification":

                best_missing = max(
                    missing_results,
                    key=lambda item: item["score"]
                )

            else:

                best_missing = min(
                    missing_results,
                    key=lambda item: item["score"]
                )

            config["imputation_strategy"] = (
                best_missing["strategy"]
            )

            current_score = best_missing["score"]

            results.append({

                "Intervention": (
                    "Missing Value: "
                    + best_missing["strategy"]
                ),

                "CV Score": best_missing["score"],

                "Selected": True

            })

        # -------------------------------------------------
        # 2. OUTLIER TREATMENT
        # -------------------------------------------------

        logger.info(
            "Evaluating outlier treatment."
        )

        baseline_outlier_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy=config[
                "imputation_strategy"
            ],
            clip_outliers=False
        )

        clipped_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy=config[
                "imputation_strategy"
            ],
            clip_outliers=True
        )

        baseline_outlier_score = self.evaluate_cv(
            baseline_outlier_pipeline,
            X_train,
            y_train
        )

        clipped_score = self.evaluate_cv(
            clipped_pipeline,
            X_train,
            y_train
        )

        if self.task_type == "classification":

            outlier_improved = (
                clipped_score > baseline_outlier_score
            )

        else:

            outlier_improved = (
                clipped_score < baseline_outlier_score
            )

        if outlier_improved:

            config["clip_outliers"] = True

            config["selected_interventions"].append(
                "IQR Outlier Clipping"
            )

            current_score = clipped_score

        results.append({

            "Intervention": "IQR Outlier Clipping",

            "CV Score": clipped_score,

            "Selected": outlier_improved

        })

        # -------------------------------------------------
        # 3. DUPLICATE REMOVAL
        # -------------------------------------------------

        logger.info(
            "Evaluating duplicate removal."
        )

        training_data = X_train.copy()

        training_data[self.target_column] = y_train

        cleaned_data = training_data.drop_duplicates()

        X_clean = cleaned_data.drop(
            columns=[self.target_column]
        )

        y_clean = cleaned_data[self.target_column]

        duplicate_count = (
            len(training_data) - len(cleaned_data)
        )

        duplicate_selected = False

        duplicate_score = current_score

        if duplicate_count > 0 and len(X_clean) >= 2:

            try:

                duplicate_pipeline = self.create_pipeline(
                    X_clean,
                    imputation_strategy=config[
                        "imputation_strategy"
                    ],
                    clip_outliers=config["clip_outliers"]
                )

                duplicate_score = self.evaluate_cv(
                    duplicate_pipeline,
                    X_clean,
                    y_clean
                )

                if self.task_type == "classification":

                    duplicate_selected = (
                        duplicate_score > current_score
                    )

                else:

                    duplicate_selected = (
                        duplicate_score < current_score
                    )

            except Exception:

                logger.exception(
                    "Duplicate intervention evaluation failed."
                )

        if duplicate_selected:

            config["remove_duplicates"] = True

            config["selected_interventions"].append(
                "Duplicate Removal"
            )

            current_score = duplicate_score

        results.append({

            "Intervention": "Duplicate Removal",

            "CV Score": duplicate_score,

            "Selected": duplicate_selected,

            "Removed Rows": duplicate_count

        })

        # -------------------------------------------------
        # 4. CONSTANT FEATURE REMOVAL
        # -------------------------------------------------

        logger.info(
            "Evaluating constant feature removal."
        )

        constant_features = [

            column

            for column in X_train.columns

            if X_train[column].nunique(
                dropna=True
            ) <= 1

        ]

        constant_selected = False

        constant_score = current_score

        if constant_features:

            X_without_constants = X_train.drop(
                columns=constant_features
            )

            if X_without_constants.shape[1] > 0:

                try:

                    constant_pipeline = self.create_pipeline(
                        X_without_constants,
                        imputation_strategy=config[
                            "imputation_strategy"
                        ],
                        clip_outliers=config["clip_outliers"]
                    )

                    constant_score = self.evaluate_cv(
                        constant_pipeline,
                        X_without_constants,
                        y_train
                    )

                    if self.task_type == "classification":

                        constant_selected = (
                            constant_score > current_score
                        )

                    else:

                        constant_selected = (
                            constant_score < current_score
                        )

                except Exception:

                    logger.exception(
                        "Constant feature evaluation failed."
                    )

        if constant_selected:

            config["remove_constant_features"] = True

            config["constant_features"] = constant_features

            config["selected_interventions"].append(
                "Constant Feature Removal"
            )

            current_score = constant_score

        results.append({

            "Intervention": "Constant Feature Removal",

            "CV Score": constant_score,

            "Selected": constant_selected,

            "Features": constant_features

        })

        # -------------------------------------------------
        # 5. CLASS IMBALANCE HANDLING
        # -------------------------------------------------

        logger.info(
            "Evaluating class imbalance handling."
        )

        imbalance_selected = False

        imbalance_score = current_score

        if self.task_type == "classification":

            class_counts = y_train.value_counts()

            imbalance_ratio = (
                class_counts.max() / class_counts.min()
            )

            if imbalance_ratio >= 1.5:

                try:

                    X_for_imbalance = X_train.copy()

                    y_for_imbalance = y_train.copy()

                    if config["remove_duplicates"]:

                        X_for_imbalance = X_clean.copy()

                        y_for_imbalance = y_clean.copy()

                    if config["remove_constant_features"]:

                        X_for_imbalance = (
                            X_for_imbalance.drop(
                                columns=config[
                                    "constant_features"
                                ]
                            )
                        )

                    preprocessor = self.create_pipeline(
                        X_for_imbalance,
                        imputation_strategy=config[
                            "imputation_strategy"
                        ],
                        clip_outliers=config["clip_outliers"]
                    ).named_steps["preprocessor"]

                    sampling_pipeline = ImbPipeline([

                        (
                            "preprocessor",
                            preprocessor
                        ),

                        (
                            "sampler",
                            RandomOverSampler(
                                random_state=self.random_state
                            )
                        ),

                        (
                            "model",
                            self.get_model()
                        )

                    ])

                    imbalance_score = self.evaluate_cv(
                        sampling_pipeline,
                        X_for_imbalance,
                        y_for_imbalance
                    )

                    imbalance_selected = (
                        imbalance_score > current_score
                    )

                except Exception:

                    logger.exception(
                        "Class imbalance evaluation failed."
                    )

            if imbalance_selected:

                config["resampling"] = "random_over"

                config["selected_interventions"].append(
                    "Random Oversampling"
                )

                current_score = imbalance_score

            results.append({

                "Intervention": "Class Imbalance Handling",

                "CV Score": imbalance_score,

                "Selected": imbalance_selected

            })

        # -------------------------------------------------
        # 6. FINAL CONFIGURATION
        # -------------------------------------------------

        config["baseline_cv_score"] = baseline_score

        config["final_cv_score"] = current_score

        config["cv_improvement"] = (

            current_score - baseline_score

            if self.task_type == "classification"

            else baseline_score - current_score

        )

        config["task_type"] = self.task_type

        config["target_column"] = self.target_column

        config["evaluation_results"] = pd.DataFrame(
            results
        )

        logger.info("=" * 60)

        logger.info(
            "INTERVENTION SELECTION COMPLETED"
        )

        logger.info(
            "Selected interventions: %s",
            config["selected_interventions"]
        )

        logger.info(
            "Baseline CV score: %.4f",
            baseline_score
        )

        logger.info(
            "Final CV score: %.4f",
            current_score
        )

        logger.info(
            "CV improvement: %.4f",
            config["cv_improvement"]
        )

        logger.info("=" * 60)

        return config