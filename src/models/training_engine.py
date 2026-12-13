import pandas as pd
import numpy as np

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold,
    KFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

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

        else:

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

        # ---------------------------------------------
        # DUPLICATE REMOVAL
        # Training data only. Test data remains untouched.
        # ---------------------------------------------

        if config.get("remove_duplicates", False):

            training_data = self.X_train.copy()

            training_data[self.target_column] = (
                self.y_train
            )

            original_rows = len(training_data)

            training_data = training_data.drop_duplicates()

            removed_rows = (
                original_rows - len(training_data)
            )

            self.X_train = training_data.drop(
                columns=[self.target_column]
            )

            self.y_train = training_data[
                self.target_column
            ]

            self.applied_interventions.append(
                f"Duplicate removal: {removed_rows} rows removed"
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

        return X, y

    # =====================================================
    # 4. PREPROCESSING PIPELINE
    # =====================================================

    def create_preprocessor(self, X):

        numeric_features = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        transformers = []

        imputation_strategy = self.intervention_config.get(
            "imputation_strategy",
            "median"
        )

        clip_outliers = self.intervention_config.get(
            "clip_outliers",
            False
        )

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

        if not transformers:
            raise ValueError(
                "No usable input features found."
            )

        return ColumnTransformer(
            transformers=transformers
        )

    # =====================================================
    # 5. BUILD TRAINING PIPELINE
    # =====================================================

    def create_training_pipeline(self, X, algorithm):

        preprocessor = self.create_preprocessor(X)

        resampling = self.intervention_config.get(
            "resampling",
            "none"
        )

        if resampling == "random_over":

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
    # 6. AUTOMATIC ALGORITHM SELECTION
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
    # 7. CROSS-VALIDATION CONFIGURATION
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
    # 8. CLASSIFICATION METRICS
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
    # 9. REGRESSION METRICS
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
    # 10. AUTOMATIC MODEL TRAINING
    # =====================================================

    def train_models(self, test_size=None):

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

        results = []
        trained_models = {}
        errors = {}

        for name, algorithm in models.items():

            try:

                pipeline = self.create_training_pipeline(
                    X_train,
                    algorithm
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

                # Fit final pipeline on training data.
                pipeline.fit(
                    X_train,
                    y_train
                )

                train_predictions = pipeline.predict(
                    X_train
                )

                test_predictions = pipeline.predict(
                    X_test
                )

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
                        "CV F1 Score": round(cv_score, 4)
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
                        "CV RMSE": round(-cv_score, 4)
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

            except Exception as error:

                errors[name] = str(error)

        if not results:

            raise RuntimeError(
                f"No models trained successfully. Errors: {errors}"
            )

        # =================================================
        # 11. AUTOMATIC ALGORITHM RANKING
        # =================================================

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
        # 12. SELECT BEST ALGORITHM
        # =================================================

        best_model_name = results_df.iloc[0]["Model"]

        best_model = trained_models[best_model_name]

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