import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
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


class MLTrainingEngine:

    def __init__(self, dataframe, target_column, task_type):

        self.df = dataframe.copy()
        self.target_column = target_column
        self.task_type = task_type.lower()

        if target_column not in self.df.columns:
            raise ValueError("Target column not found.")

        if self.task_type not in ["classification", "regression"]:
            raise ValueError(
                "Task type must be classification or regression."
            )

    # 1. Prepare dataset
    def prepare_data(self):

        data = self.df.dropna(
            subset=[self.target_column]
        ).copy()

        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        if X.empty:
            raise ValueError("No input features found.")

        if y.nunique() < 2:
            raise ValueError(
                "Target must contain at least two unique values."
            )

        if self.task_type == "regression":

            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError(
                    "Regression target must be numerical."
                )

        if self.task_type == "classification":

            if y.nunique() > 20:
                raise ValueError(
                    "Target has more than 20 unique values. "
                    "Verify the classification task."
                )

            if y.value_counts().min() < 2:
                raise ValueError(
                    "Each class needs at least two records."
                )

        return X, y

    # 2. Create preprocessing pipeline
    def create_preprocessor(self, X):

        numeric_features = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_features = X.select_dtypes(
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
                ("categorical", categorical_pipeline, categorical_features)
            )

        return ColumnTransformer(transformers)

    # 3. Select machine learning algorithms
    def get_models(self, training_rows):

        if self.task_type == "classification":

            return {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                ),

                "Decision Tree": DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced"
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight="balanced"
                ),

                "SVM": SVC(
                    class_weight="balanced"
                ),

                "KNN": KNeighborsClassifier(
                    n_neighbors=min(5, training_rows)
                )
            }

        return {
            "Linear Regression": LinearRegression(),

            "Ridge Regression": Ridge(),

            "Lasso Regression": Lasso(),

            "Decision Tree Regressor": DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),

            "SVR": SVR()
        }

    # 4. Calculate classification metrics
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

    # 5. Calculate regression metrics
    def regression_metrics(self, y_true, predictions):

        mse = mean_squared_error(
            y_true,
            predictions
        )

        return {
            "MAE": round(
                mean_absolute_error(y_true, predictions), 4
            ),

            "RMSE": round(
                np.sqrt(mse), 4
            ),

            "R2 Score": round(
                r2_score(y_true, predictions), 4
            ) if len(y_true) >= 2 else np.nan
        }

    # 6. Train and evaluate models
    def train_models(self, test_size=0.2):

        X, y = self.prepare_data()

        stratify = (
            y if self.task_type == "classification"
            else None
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=stratify
        )

        models = self.get_models(len(X_train))

        results = []
        trained_models = {}
        errors = {}

        for name, algorithm in models.items():

            try:

                # Create a fresh preprocessing pipeline per model
                pipeline = Pipeline([
                    (
                        "preprocessor",
                        self.create_preprocessor(X_train)
                    ),
                    ("model", algorithm)
                ])

                # Train model
                pipeline.fit(X_train, y_train)

                # Training predictions
                train_predictions = pipeline.predict(X_train)

                # Testing predictions
                test_predictions = pipeline.predict(X_test)

                if self.task_type == "classification":

                    train_metrics = self.classification_metrics(
                        y_train,
                        train_predictions
                    )

                    test_metrics = self.classification_metrics(
                        y_test,
                        test_predictions
                    )

                else:

                    train_metrics = self.regression_metrics(
                        y_train,
                        train_predictions
                    )

                    test_metrics = self.regression_metrics(
                        y_test,
                        test_predictions
                    )

                result = {"Model": name}

                for metric in train_metrics:

                    result[f"Train {metric}"] = train_metrics[metric]

                    result[f"Test {metric}"] = test_metrics[metric]

                results.append(result)

                trained_models[name] = pipeline

            except Exception as error:

                errors[name] = str(error)

        if not results:

            raise RuntimeError(
                f"No models trained successfully. Errors: {errors}"
            )

        results_df = pd.DataFrame(results)

        if self.task_type == "classification":

            results_df = results_df.sort_values(
                by="Test F1 Score",
                ascending=False
            )

        else:

            results_df = results_df.sort_values(
                by="Test RMSE",
                ascending=True
            )

        return {
            "results": results_df.reset_index(drop=True),
            "trained_models": trained_models,
            "errors": errors,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test
        }