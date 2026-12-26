
import logging

import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold,
    KFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer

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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

from src.optimization.data_splitter import SharedDataSplitter
from src.optimization.intervention_engine import IQRClipper


# =====================================================
# BACKEND LOGGER
# =====================================================

logger = logging.getLogger("ModelDoctor")


# =====================================================
# CUSTOM TRANSFORMER: DATETIME EXTRACTION
# =====================================================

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

            day_of_week = dates.dt.dayofweek

            extracted_features.extend([

                dates.dt.year.to_numpy(dtype=float),

                dates.dt.month.to_numpy(dtype=float),

                dates.dt.day.to_numpy(dtype=float),

                day_of_week.to_numpy(dtype=float),

                dates.dt.dayofyear.to_numpy(dtype=float),

                dates.dt.hour.to_numpy(dtype=float),

                dates.dt.minute.to_numpy(dtype=float),

                dates.dt.second.to_numpy(dtype=float),

                dates.dt.quarter.to_numpy(dtype=float),

                dates.dt.is_month_start.astype(float).to_numpy(),

                dates.dt.is_month_end.astype(float).to_numpy(),

                (day_of_week >= 5).astype(float).to_numpy()

            ])

        if not extracted_features:
            return np.empty((len(dataframe), 0))

        return np.column_stack(extracted_features)
# =====================================================
# CUSTOM TRANSFORMER: TEXT NORMALIZATION
# =====================================================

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


# =====================================================
# CUSTOM TRANSFORMER: BOOLEAN TO NUMERIC
# =====================================================

class BooleanToNumericTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        dataframe = pd.DataFrame(X)

        dataframe = dataframe.apply(
            pd.to_numeric,
            errors="coerce"
        )

        return dataframe.astype(
            np.float64
        ).to_numpy()


# =====================================================
# MAIN TRAINING ENGINE
# =====================================================

class MLTrainingEngine:

    def __init__(
        self,
        dataframe,
        target_column,
        task_type="auto",
        random_state=42,
        test_size=0.2,
        shared_split=None,
        intervention_config=None
    ):

        logger.info("=" * 60)
        logger.info("INITIALIZING MODELDOCTOR TRAINING ENGINE")
        logger.info("=" * 60)

        self.df = dataframe.copy()

        self.target_column = target_column
        self.random_state = random_state
        self.test_size = test_size

        self.intervention_config = intervention_config or {}

        if target_column not in self.df.columns:
            raise ValueError("Target column not found.")

        self.df = self.df.dropna(
            subset=[target_column]
        ).copy()

        if self.df.empty:
            raise ValueError("No usable records remain.")

        if task_type.lower() == "auto":

            self.task_type = self.detect_task_type()

        else:

            self.task_type = task_type.lower()

        if self.task_type not in [
            "classification",
            "regression"
        ]:

            raise ValueError(
                "Task type must be classification, regression or auto."
            )

        logger.info("Target column: %s", target_column)
        logger.info("Detected task: %s", self.task_type)
        logger.info("Dataset shape: %s", self.df.shape)

        if self.intervention_config:

            config_target = self.intervention_config.get(
                "target_column"
            )

            config_task = self.intervention_config.get(
                "task_type"
            )

            if (
                config_target is not None
                and config_target != target_column
            ):

                raise ValueError(
                    "Intervention configuration target does not match."
                )

            if (
                config_task is not None
                and config_task != self.task_type
            ):

                raise ValueError(
                    "Intervention configuration task type does not match."
                )

        # ---------------------------------------------
        # SHARED DATA SPLIT
        # ---------------------------------------------

        if shared_split is not None:

            self.shared_split = shared_split

            if shared_split["target_column"] != target_column:

                raise ValueError(
                    "Shared split target does not match target_column."
                )

            if shared_split["task_type"] != self.task_type:

                raise ValueError(
                    "Shared split task type does not match."
                )

            logger.info("Using existing shared train/test split.")

        else:

            logger.info("Creating shared train/test split.")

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

        if len(self.X_train) != len(self.y_train):
            raise ValueError(
                "Training feature/target sizes do not match."
            )

        if len(self.X_test) != len(self.y_test):
            raise ValueError(
                "Testing feature/target sizes do not match."
            )

        self.applied_interventions = []

        self.apply_intervention_configuration()

        logger.info("Training engine initialized successfully.")

    # =====================================================
    # 1. AUTOMATIC TASK DETECTION
    # =====================================================

    def detect_task_type(self):

        target = self.df[self.target_column].dropna()

        unique_values = target.nunique()

        if unique_values < 2:

            raise ValueError(
                "Target must contain at least two unique values."
            )

        if not pd.api.types.is_numeric_dtype(target):

            return "classification"

        if (
            pd.api.types.is_bool_dtype(target)
            or unique_values <= 20
        ):

            return "classification"

        return "regression"

    # =====================================================
    # 2. APPLY INTERVENTION CONFIGURATION
    # =====================================================

    def apply_intervention_configuration(self):

        config = self.intervention_config

        if not config:
            return

        logger.info("Applying configured data interventions.")

        # ---------------------------------------------
        # DUPLICATE REMOVAL
        # ---------------------------------------------

        if config.get("remove_duplicates", False):

            logger.info("Applying duplicate removal.")

            training_data = self.X_train.copy()

            training_data[self.target_column] = self.y_train

            original_rows = len(training_data)

            training_data = training_data.drop_duplicates()

            removed_rows = original_rows - len(training_data)

            self.X_train = training_data.drop(
                columns=[self.target_column]
            )

            self.y_train = training_data[
                self.target_column
            ]

            self.applied_interventions.append(
                f"Duplicate removal: {removed_rows} rows removed"
            )

            logger.info(
                "Duplicate removal completed. Removed: %s",
                removed_rows
            )

        # ---------------------------------------------
        # CONSTANT FEATURE REMOVAL
        # ---------------------------------------------

        if config.get("remove_constant_features", False):

            constant_features = config.get(
                "constant_features", []
            )

            existing_features = [
                feature
                for feature in constant_features
                if feature in self.X_train.columns
            ]

            if existing_features:

                self.X_train = self.X_train.drop(
                    columns=existing_features
                )

                self.X_test = self.X_test.drop(
                    columns=existing_features
                )

                self.applied_interventions.append(
                    "Constant features removed: "
                    + ", ".join(existing_features)
                )

                logger.info(
                    "Removed constant features: %s",
                    existing_features
                )

        if self.X_train.empty:

            raise ValueError(
                "No features remain after applying interventions."
            )

        if self.X_train.columns.tolist() != self.X_test.columns.tolist():

            raise ValueError(
                "Training and testing feature columns do not match."
            )

    # =====================================================
    # 3. DATA PREPARATION
    # =====================================================

    def prepare_data(self):

        logger.info("Preparing training data.")

        X = self.X_train
        y = self.y_train

        if X.empty:
            raise ValueError("No input features found.")

        if y.nunique() < 2:

            raise ValueError(
                "Training target must contain at least two unique values."
            )

        if self.task_type == "classification":

            if y.value_counts().min() < 2:

                raise ValueError(
                    "Each classification class needs at least "
                    "two training records."
                )

        if self.task_type == "regression":

            if not pd.api.types.is_numeric_dtype(y):

                raise ValueError(
                    "Regression target must be numerical."
                )

        logger.info(
            "Training data prepared: %s rows, %s features.",
            X.shape[0],
            X.shape[1]
        )

        return X, y

    # =====================================================
    # 4. AUTOMATIC DATA TYPE DETECTION
    # =====================================================

    def detect_feature_types(self, X):

        logger.info("Starting automatic data type detection.")

        numeric_features = []
        categorical_features = []
        boolean_features = []
        datetime_features = []
        text_features = []
        identifier_features = []

        for column in X.columns:

            series = X[column]

            column_name = str(column).lower()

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
                column_name in id_keywords
                or column_name.endswith("_id")
                or column_name.startswith("id_")
            )

            unique_ratio = (
                series.nunique(dropna=True)
                / max(series.notna().sum(), 1)
            )

            is_boolean = pd.api.types.is_bool_dtype(series)

            looks_like_identifier = (
                name_is_identifier
                or (
                    unique_ratio >= 0.98
                    and len(series) >= 50
                    and series.nunique(dropna=True) > 2
                    and not is_boolean
                    and not pd.api.types.is_datetime64_any_dtype(series)
                )
            )

            if looks_like_identifier:

                identifier_features.append(column)

                continue

            # -----------------------------------------
            # BOOLEAN DETECTION
            # -----------------------------------------

            if pd.api.types.is_bool_dtype(series):

                boolean_features.append(column)

                continue

            # -----------------------------------------
            # NUMERIC DETECTION
            # -----------------------------------------

            if pd.api.types.is_numeric_dtype(series):

                numeric_features.append(column)

                continue

            # -----------------------------------------
            # DATETIME DETECTION
            # -----------------------------------------

            if pd.api.types.is_datetime64_any_dtype(series):

                datetime_features.append(column)

                continue

            # -----------------------------------------
            # OBJECT / STRING ANALYSIS
            # -----------------------------------------

            non_null = series.dropna()

            if non_null.empty:

                categorical_features.append(column)

                continue

            sample = non_null.astype(str).head(1000)

            name_suggests_date = any(
                keyword in column_name
                for keyword in [
                    "date",
                    "time",
                    "timestamp",
                    "datetime"
                ]
            )

            has_date_pattern = sample.str.contains(
                r"[-/:T]",
                regex=True
            ).mean() >= 0.5

            has_month_name = sample.str.contains(
                r"[A-Za-z]{3,}",
                regex=True
            ).mean() >= 0.5

            is_date_candidate = (
                name_suggests_date
                or has_date_pattern
                or has_month_name
            )

            if is_date_candidate:

                parsed_dates = pd.to_datetime(
                    sample,
                    errors="coerce",
                    utc=True
                )

                date_ratio = parsed_dates.notna().mean()

                if date_ratio >= 0.80:

                    datetime_features.append(column)

                    continue

            # -----------------------------------------
            # TEXT VS CATEGORICAL DETECTION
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

                text_features.append(column)

            else:

                categorical_features.append(column)

        logger.info(
            "Numerical columns: %s",
            numeric_features
        )

        logger.info(
            "Categorical columns: %s",
            categorical_features
        )

        logger.info(
            "Boolean columns: %s",
            boolean_features
        )

        logger.info(
            "DateTime columns: %s",
            datetime_features
        )

        logger.info(
            "Text columns: %s",
            text_features
        )

        logger.info(
            "Identifier columns excluded: %s",
            identifier_features
        )

        return {

            "numeric": numeric_features,

            "categorical": categorical_features,

            "boolean": boolean_features,

            "datetime": datetime_features,

            "text": text_features,

            "identifier": identifier_features

        }

    # =====================================================
    # 5. UNIVERSAL PREPROCESSING PIPELINE
    # =====================================================

    def create_preprocessor(self, X):

        logger.info("Building universal preprocessing pipeline.")

        feature_types = self.detect_feature_types(X)

        transformers = []

        imputation_strategy = self.intervention_config.get(
            "imputation_strategy",
            "median"
        )

        clip_outliers = self.intervention_config.get(
            "clip_outliers",
            False
        )

        # ---------------------------------------------
        # NUMERICAL FEATURES
        # ---------------------------------------------

        numeric_features = feature_types["numeric"]

        if numeric_features:

            numeric_steps = [

                (
                    "imputer",
                    SimpleImputer(
                        strategy=imputation_strategy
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

            numeric_pipeline = Pipeline(
                numeric_steps
            )

            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    numeric_features
                )
            )

        # ---------------------------------------------
        # BOOLEAN FEATURES
        # ---------------------------------------------

        boolean_features = feature_types["boolean"]

        if boolean_features:

            boolean_pipeline = Pipeline([

                (
                    "boolean_converter",
                    BooleanToNumericTransformer()
                ),

                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=0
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
                    boolean_features
                )
            )

        # ---------------------------------------------
        # CATEGORICAL FEATURES
        # ---------------------------------------------

        categorical_features = (
            feature_types["categorical"]
        )

        if categorical_features:

            categorical_pipeline = Pipeline([

                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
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
                    categorical_features
                )
            )

        # ---------------------------------------------
        # DATETIME FEATURES
        # ---------------------------------------------

        datetime_features = feature_types["datetime"]

        if datetime_features:

            datetime_pipeline = Pipeline([

                (
                    "extractor",
                    DateTimeFeatureExtractor()
                ),

                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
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
                    datetime_features
                )
            )

        # ---------------------------------------------
        # TEXT FEATURES
        # ---------------------------------------------

        text_features = feature_types["text"]

        for index, column in enumerate(text_features):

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
                "Identifier columns will be excluded from training."
            )

        if not transformers:

            raise ValueError(
                "No usable features found after data type detection."
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        logger.info(
            "Universal preprocessing pipeline created successfully."
        )

        return preprocessor

    # =====================================================
    # 6. BUILD TRAINING PIPELINE
    # =====================================================

    def create_training_pipeline(self, X, algorithm):

        logger.info(
            "Creating preprocessing and model pipeline."
        )

        preprocessor = self.create_preprocessor(X)

        resampling = self.intervention_config.get(
            "resampling",
            "none"
        )

        if resampling == "random_over":

            logger.info(
                "Random oversampling enabled."
            )

            return ImbPipeline([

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
                    algorithm
                )

            ])

        elif resampling == "none":

            return Pipeline([

                (
                    "preprocessor",
                    preprocessor
                ),

                (
                    "model",
                    algorithm
                )

            ])

        else:

            raise ValueError(
                f"Unsupported resampling strategy: {resampling}"
            )

    # =====================================================
    # 7. AUTOMATIC ALGORITHM SELECTION
    # =====================================================

    def get_models(self, training_rows):

        if self.task_type == "classification":

            return {

                "Logistic Regression": LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced"
                ),

                "Decision Tree": DecisionTreeClassifier(
                    random_state=self.random_state,
                    class_weight="balanced"
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=self.random_state,
                    class_weight="balanced"
                ),

                "SVM": SVC(
                    class_weight="balanced"
                ),

                "KNN": KNeighborsClassifier(
                    n_neighbors=min(
                        5,
                        max(1, training_rows // 2)
                    )
                )

            }

        return {

            "Linear Regression": LinearRegression(),

            "Ridge Regression": Ridge(),

            "Lasso Regression": Lasso(),

            "Decision Tree Regressor": DecisionTreeRegressor(
                random_state=self.random_state
            ),

            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=100,
                random_state=self.random_state
            ),

            "SVR": SVR()

        }

    # =====================================================
    # 8. CROSS-VALIDATION CONFIGURATION
    # =====================================================

    def get_cross_validation(self, y_train):

        if self.task_type == "classification":

            smallest_class = int(
                y_train.value_counts().min()
            )

            splits = min(5, smallest_class)

            if splits < 2:

                raise ValueError(
                    "Not enough samples for stratified cross-validation."
                )

            return StratifiedKFold(
                n_splits=splits,
                shuffle=True,
                random_state=self.random_state
            )

        splits = min(5, len(y_train))

        if splits < 2:

            raise ValueError(
                "Not enough samples for cross-validation."
            )

        return KFold(
            n_splits=splits,
            shuffle=True,
            random_state=self.random_state
        )

    # =====================================================
    # 9. CLASSIFICATION METRICS
    # =====================================================

    def classification_metrics(self, y_true, predictions):

        return {

            "Accuracy": round(
                accuracy_score(y_true, predictions), 4
            ),

            "Precision": round(
                precision_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0
                ), 4
            ),

            "Recall": round(
                recall_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0
                ), 4
            ),

            "F1 Score": round(
                f1_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0
                ), 4
            )

        }

    # =====================================================
    # 10. REGRESSION METRICS
    # =====================================================

    def regression_metrics(self, y_true, predictions):

        mse = mean_squared_error(
            y_true,
            predictions
        )

        return {

            "MAE": round(
                mean_absolute_error(
                    y_true,
                    predictions
                ), 4
            ),

            "RMSE": round(
                np.sqrt(mse), 4
            ),

            "R2 Score": round(
                r2_score(y_true, predictions), 4
            ) if len(y_true) >= 2 else np.nan

        }

    # =====================================================
    # 11. AUTOMATIC MODEL TRAINING
    # =====================================================

    def train_models(self, test_size=None):

        log_separator = "=" * 60

        logger.info(log_separator)
        logger.info("STARTING CLASSICAL ML MODEL TRAINING")
        logger.info(log_separator)

        X_train, y_train = self.prepare_data()

        X_test = self.X_test
        y_test = self.y_test

        cv = self.get_cross_validation(y_train)

        scoring = (
            "f1_weighted"
            if self.task_type == "classification"
            else "neg_root_mean_squared_error"
        )

        models = self.get_models(
            len(X_train)
        )

        logger.info(
            "Number of candidate models: %s",
            len(models)
        )

        results = []

        trained_models = {}

        errors = {}

        # ---------------------------------------------
        # INDIVIDUAL MODEL TRAINING
        # ---------------------------------------------

        for name, algorithm in models.items():

            logger.info("-" * 50)

            logger.info(
                "MODEL TRAINING STARTED: %s",
                name
            )

            try:

                pipeline = self.create_training_pipeline(
                    X_train,
                    algorithm
                )

                logger.info(
                    "%s: Starting cross-validation.",
                    name
                )

                cv_scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=scoring,
                    error_score="raise"
                )

                cv_score = float(
                    np.mean(cv_scores)
                )

                logger.info(
                    "%s: Cross-validation completed. Score: %.4f",
                    name,
                    cv_score
                )

                # -------------------------------------
                # FINAL MODEL FITTING
                # -------------------------------------

                logger.info(
                    "%s: Fitting final model.",
                    name
                )

                pipeline.fit(
                    X_train,
                    y_train
                )

                logger.info(
                    "%s: Model fitting completed.",
                    name
                )

                # -------------------------------------
                # TRAINING PREDICTIONS
                # -------------------------------------

                train_predictions = pipeline.predict(
                    X_train
                )

                # -------------------------------------
                # TEST PREDICTIONS
                # -------------------------------------

                test_predictions = pipeline.predict(
                    X_test
                )

                # -------------------------------------
                # METRICS
                # -------------------------------------

                if self.task_type == "classification":

                    train_metrics = self.classification_metrics(
                        y_train,
                        train_predictions
                    )

                    test_metrics = self.classification_metrics(
                        y_test,
                        test_predictions
                    )

                    result = {

                        "Model": name,

                        "CV F1 Score": round(
                            cv_score, 4
                        )

                    }

                else:

                    train_metrics = self.regression_metrics(
                        y_train,
                        train_predictions
                    )

                    test_metrics = self.regression_metrics(
                        y_test,
                        test_predictions
                    )

                    result = {

                        "Model": name,

                        "CV RMSE": round(
                            -cv_score, 4
                        )

                    }

                for metric in train_metrics:

                    result[f"Train {metric}"] = (
                        train_metrics[metric]
                    )

                    result[f"Test {metric}"] = (
                        test_metrics[metric]
                    )

                results.append(result)

                trained_models[name] = pipeline

                logger.info(
                    "%s: Evaluation completed.",
                    name
                )

                logger.info(
                    "%s: Training and evaluation successful.",
                    name
                )

            except Exception as error:

                errors[name] = str(error)

                logger.exception(
                    "%s: Model training failed.",
                    name
                )

        # ---------------------------------------------
        # CHECK SUCCESSFUL MODELS
        # ---------------------------------------------

        if not results:

            logger.error(
                "All candidate models failed."
            )

            raise RuntimeError(
                f"No models trained successfully. Errors: {errors}"
            )

        # =================================================
        # 12. AUTOMATIC ALGORITHM RANKING
        # =================================================

        logger.info(
            "Starting model comparison and ranking."
        )

        results_df = pd.DataFrame(results)

        if self.task_type == "classification":

            results_df = results_df.sort_values(
                by="CV F1 Score",
                ascending=False
            )

        else:

            results_df = results_df.sort_values(
                by="CV RMSE",
                ascending=True
            )

        results_df = results_df.reset_index(
            drop=True
        )

        # =================================================
        # 13. SELECT BEST ALGORITHM
        # =================================================

        best_model_name = results_df.iloc[0]["Model"]

        best_model = trained_models[best_model_name]

        logger.info(
            "BEST MODEL SELECTED: %s",
            best_model_name
        )

        logger.info(
            "Model selection based on cross-validation performance."
        )

        logger.info(log_separator)

        logger.info(
            "ALL MODEL TRAINING OPERATIONS COMPLETED."
        )

        logger.info(log_separator)

        return {

            "task_type": self.task_type,

            "results": results_df,

            "trained_models": trained_models,

            "best_model_name": best_model_name,

            "best_model": best_model,

            "errors": errors,

            "X_train": X_train,

            "X_test": X_test,

            "y_train": y_train,

            "y_test": y_test,

            "shared_split": self.shared_split,

            "intervention_config": self.intervention_config,

            "applied_interventions": self.applied_interventions

        }
