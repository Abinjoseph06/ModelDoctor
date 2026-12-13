import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.base import clone

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler

from src.optimization.data_splitter import SharedDataSplitter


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

        self.df = dataframe.copy()
        self.target_column = target_column
        self.task_type = task_type
        self.random_state = random_state
        self.test_size = test_size

        if target_column not in self.df.columns:
            raise ValueError("Target column does not exist.")

        # Remove records with missing target values.
        self.df = self.df.dropna(
            subset=[target_column]
        ).copy()

        if self.df.empty:
            raise ValueError("No usable rows remain.")

        if self.task_type == "auto":
            self.task_type = self.detect_task_type()

        if self.task_type not in [
            "classification",
            "regression"
        ]:
            raise ValueError("Invalid task type.")

        # Create ONE shared train/test split.
        self.splitter = SharedDataSplitter(
            dataframe=self.df,
            target_column=self.target_column,
            task_type=self.task_type,
            test_size=self.test_size,
            random_state=self.random_state
        )

        self.shared_split = self.splitter.create_split()

        # Reuse the same partitions for every intervention.
        self.X_train = self.shared_split["X_train"]
        self.X_test = self.shared_split["X_test"]

        self.y_train = self.shared_split["y_train"]
        self.y_test = self.shared_split["y_test"]

    # =====================================================
    # TASK DETECTION
    # =====================================================

    def detect_task_type(self):

        target = self.df[self.target_column]

        if (
            target.dtype == "object"
            or target.dtype == "bool"
            or target.nunique() <= 20
        ):
            return "classification"

        return "regression"

    # =====================================================
    # MODEL CREATION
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
    # CROSS-VALIDATION CONFIGURATION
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

        return self.convert_cv_score(scores.mean())

    # =====================================================
    # PREPROCESSING PIPELINE
    # =====================================================

    def create_pipeline(
        self,
        X,
        imputation_strategy="median",
        clip_outliers=False
    ):

        numerical_columns = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        transformers = []

        if numerical_columns:

            numerical_steps = [
                (
                    "imputer",
                    SimpleImputer(
                        strategy=imputation_strategy
                    )
                )
            ]

            if clip_outliers:

                numerical_steps.append(
                    ("outlier_clipper", IQRClipper())
                )

            numerical_steps.append(
                ("scaler", StandardScaler())
            )

            numerical_pipeline = Pipeline(
                numerical_steps
            )

            transformers.append(
                (
                    "numerical",
                    numerical_pipeline,
                    numerical_columns
                )
            )

        if categorical_columns:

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
                    categorical_columns
                )
            )

        if not transformers:
            raise ValueError(
                "No usable feature columns found."
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", self.get_model())
        ])

    # =====================================================
    # TEST METRICS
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

            "Test R2": r2_score(
                y_test,
                predictions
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
    # MISSING VALUE INTERVENTION
    # =====================================================

    def evaluate_missing_value_interventions(self):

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

                pipeline.fit(X_train, y_train)

                predictions = pipeline.predict(X_test)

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

            except Exception as error:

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
    # OUTLIER INTERVENTION
    # =====================================================

    def evaluate_outlier_interventions(self):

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

                pipeline.fit(X_train, y_train)

                predictions = pipeline.predict(X_test)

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

            except Exception as error:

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
    # DUPLICATE RECORD INTERVENTION
    # =====================================================

    def evaluate_duplicate_intervention(self):

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        training_data = X_train.copy()

        training_data[self.target_column] = y_train

        original_rows = len(training_data)

        # Remove exact duplicates from training data only.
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

        # Both models use the same CV fold count.
        # This avoids a different fold count for the baseline.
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

        baseline_pipeline.fit(X_train, y_train)

        treated_pipeline.fit(X_clean, y_clean)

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
    # CONSTANT FEATURE INTERVENTION
    # =====================================================

    def evaluate_constant_feature_intervention(self):

        X_train = self.X_train
        X_test = self.X_test

        y_train = self.y_train
        y_test = self.y_test

        # Detect constants using training data only.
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

        baseline_pipeline.fit(X_train, y_train)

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
    # CLASS IMBALANCE INTERVENTION
    # =====================================================

    def evaluate_class_imbalance_intervention(self):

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

        # Identify numerical and categorical columns.
        numerical_columns = X_train.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = X_train.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        # First-stage preprocessing:
        # numerical columns remain numerical;
        # categorical columns are ordinal encoded.
        transformers = []

        if numerical_columns:

            numerical_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                )
            ])

            transformers.append(
                (
                    "numerical",
                    numerical_pipeline,
                    numerical_columns
                )
            )

        if categorical_columns:

            categorical_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1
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

        if not transformers:
            raise ValueError(
                "No usable features available."
            )

        pre_smote = ColumnTransformer(
            transformers=transformers,
            sparse_threshold=0
        )

        # Determine categorical feature positions
        # after ColumnTransformer transformation.
        numerical_count = len(numerical_columns)

        categorical_indices = list(
            range(
                numerical_count,
                numerical_count + len(categorical_columns)
            )
        )

        # Second-stage preprocessing:
        # one-hot encode categorical values after resampling.
        post_transformers = []

        if numerical_columns:

            numerical_indices = list(
                range(numerical_count)
            )

            post_transformers.append(
                (
                    "numerical",
                    StandardScaler(),
                    numerical_indices
                )
            )

        if categorical_indices:

            post_transformers.append(
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    ),
                    categorical_indices
                )
            )

        post_smote = ColumnTransformer(
            transformers=post_transformers
        )

        # Choose an appropriate resampling strategy.
        if categorical_indices and numerical_columns:

            sampler = SMOTENC(
                categorical_features=categorical_indices,
                random_state=self.random_state,
                k_neighbors=min(
                    5,
                    minimum_class_count - 1
                )
            )

            sampler_name = "SMOTENC"

        elif numerical_columns:

            sampler = SMOTE(
                random_state=self.random_state,
                k_neighbors=min(
                    5,
                    minimum_class_count - 1
                )
            )

            sampler_name = "SMOTE"

        else:

            # SMOTENC requires at least one continuous feature.
            # For categorical-only datasets, random oversampling
            # avoids creating invalid synthetic category values.
            sampler = RandomOverSampler(
                random_state=self.random_state
            )

            sampler_name = "Random Oversampling"

        smote_pipeline = ImbPipeline([
            ("pre_smote", pre_smote),
            ("sampler", sampler),
            ("post_smote", post_smote),
            ("model", self.get_model())
        ])

        # Baseline: no resampling.
        baseline_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy="median"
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

        # Treated: oversampling only inside training folds.
        smote_cv = self.evaluate_cv(
            smote_pipeline,
            X_train,
            y_train
        )

        smote_pipeline.fit(
            X_train,
            y_train
        )

        smote_predictions = smote_pipeline.predict(
            X_test
        )

        smote_metrics = self.calculate_metrics(
            y_test,
            smote_predictions
        )

        baseline_test = baseline_metrics["Test F1"]

        smote_test = smote_metrics["Test F1"]

        cv_improvement = smote_cv - baseline_cv

        test_improvement = smote_test - baseline_test

        # Calculate resampled class distribution for reporting.
        fitted_preprocessor = smote_pipeline.named_steps[
            "pre_smote"
        ]

        transformed_training_data = (
            fitted_preprocessor.transform(X_train)
        )

        fitted_sampler = clone(sampler)

        _, resampled_y = fitted_sampler.fit_resample(
            transformed_training_data,
            y_train
        )

        balanced_distribution = (
            pd.Series(resampled_y)
            .value_counts()
            .to_dict()
        )

        return {
            "original_class_distribution": (
                y_train.value_counts().to_dict()
            ),

            "balanced_class_distribution": (
                balanced_distribution
            ),

            "baseline_cv_score": baseline_cv,
            "smote_cv_score": smote_cv,
            "cv_improvement": cv_improvement,

            "baseline_test_metrics": baseline_metrics,
            "smote_test_metrics": smote_metrics,

            "test_improvement": test_improvement,

            "intervention_improved": cv_improvement > 0,

            "selected_method": (
                sampler_name
                if cv_improvement > 0
                else "Baseline"
            )
        }
    # =====================================================
    # CV-ONLY INTERVENTION CONFIGURATION
    # =====================================================

    def select_intervention_config(self):

        """
        Select data interventions using training data
        and cross-validation only.

        The test set is never accessed by this method.
        """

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

        results = []

        results.append({
            "Intervention": "Baseline",
            "CV Score": baseline_score,
            "Selected": True
        })

        # -------------------------------------------------
        # 1. MISSING VALUE STRATEGY
        # -------------------------------------------------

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

            except Exception as error:

                print(
                    f"Missing value strategy {strategy} failed: {error}"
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

            results.append({
                "Intervention": "Missing Value: "
                    + best_missing["strategy"],
                "CV Score": best_missing["score"],
                "Selected": True
            })

            current_score = best_missing["score"]

        # -------------------------------------------------
        # 2. OUTLIER TREATMENT
        # -------------------------------------------------

        baseline_outlier_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy=config["imputation_strategy"],
            clip_outliers=False
        )

        clipped_pipeline = self.create_pipeline(
            X_train,
            imputation_strategy=config["imputation_strategy"],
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

        results.append({
            "Intervention": "IQR Outlier Clipping",
            "CV Score": clipped_score,
            "Selected": outlier_improved
        })

        # -------------------------------------------------
        # 3. DUPLICATE REMOVAL
        # -------------------------------------------------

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

            except Exception as error:

                print(
                    f"Duplicate intervention failed: {error}"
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

                except Exception as error:

                    print(
                        f"Constant feature intervention failed: {error}"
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

                    if config["remove_duplicates"]:
                        X_for_imbalance = X_clean.copy()
                        y_for_imbalance = y_clean.copy()
                    else:
                        y_for_imbalance = y_train.copy()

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
                    )

                    preprocessing = preprocessor.named_steps[
                        "preprocessor"
                    ]

                    from imblearn.pipeline import Pipeline as ImbPipeline
                    from imblearn.over_sampling import RandomOverSampler

                    sampling_pipeline = ImbPipeline([
                        ("preprocessor", preprocessing),
                        (
                            "sampler",
                            RandomOverSampler(
                                random_state=self.random_state
                            )
                        ),
                        ("model", self.get_model())
                    ])

                    imbalance_score = self.evaluate_cv(
                        sampling_pipeline,
                        X_for_imbalance,
                        y_for_imbalance
                    )

                    imbalance_selected = (
                        imbalance_score > current_score
                    )

                except Exception as error:

                    print(
                        f"Class imbalance intervention failed: {error}"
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

        return config