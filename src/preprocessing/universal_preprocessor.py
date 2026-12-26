import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.data_type_detector import DataTypeDetector


class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        result = pd.DataFrame(index=df.index)

        for column in df.columns:
            dates = pd.to_datetime(
                df[column],
                errors="coerce",
                format="mixed"
            )

            result[f"{column}_year"] = dates.dt.year
            result[f"{column}_month"] = dates.dt.month
            result[f"{column}_day"] = dates.dt.day
            result[f"{column}_weekday"] = dates.dt.weekday
            result[f"{column}_hour"] = dates.dt.hour

        return result.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [
                f"x{i}" for i in range(self.n_features_in_)
            ]

        names = []

        for column in input_features:
            for feature in (
                "year", "month", "day", "weekday", "hour"
            ):
                names.append(f"{column}_{feature}")

        return np.asarray(names, dtype=object)


class TextColumnFlattener(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        df = pd.DataFrame(X)

        return (
            df.iloc[:, 0]
            .fillna("")
            .astype(str)
            .to_numpy()
        )

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features[1:], dtype=object)

        return np.asarray(["text"], dtype=object)


class BooleanToObjectTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=object)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)

        return np.asarray(
            [f"x{i}" for i in range(self.n_features_in_)],
            dtype=object
        )


class SafeTfidfVectorizer(BaseEstimator, TransformerMixin):

    def __init__(self, max_features=100, stop_words="english"):
        self.max_features = max_features
        self.stop_words = stop_words

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features,
            stop_words=self.stop_words
        )

        self.is_empty_ = False

        try:
            self.vectorizer_.fit(X)

        except ValueError as error:
            if "empty vocabulary" not in str(error).lower():
                raise

            self.is_empty_ = True

        return self

    def transform(self, X):
        if self.is_empty_:
            return csr_matrix((len(X), 1), dtype=float)

        return self.vectorizer_.transform(X)

    def get_feature_names_out(self, input_features=None):
        if self.is_empty_:
            return np.asarray(["empty_text"], dtype=object)

        return self.vectorizer_.get_feature_names_out()


class UniversalPreprocessor:

    def __init__(self):
        self.detector = None
        self.feature_groups = None
        self.preprocessor = None
        self.excluded_columns = []

    def _create_numeric_pipeline(self):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

    def _create_categorical_pipeline(self):
        return Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing"
                )
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

    def _create_boolean_pipeline(self):
        return Pipeline([
            ("convert_to_object", BooleanToObjectTransformer()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

    def _create_datetime_pipeline(self):
        return Pipeline([
            ("date_features", DateTimeFeatureExtractor()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

    def _create_text_pipeline(self):
        return Pipeline([
            ("flatten", TextColumnFlattener()),
            (
                "tfidf",
                SafeTfidfVectorizer(
                    max_features=100,
                    stop_words="english"
                )
            )
        ])

    def build_preprocessor(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "UniversalPreprocessor expects a pandas DataFrame."
            )

        if X.empty or X.shape[1] == 0:
            raise ValueError(
                "Input dataset must contain rows and feature columns."
            )

        if not X.columns.is_unique:
            raise ValueError(
                "Duplicate column names are not supported."
            )

        self.detector = DataTypeDetector(X)
        self.detector.detect_data_types()
        self.feature_groups = self.detector.get_feature_groups()

        transformers = []

        numerical = self.feature_groups["Numerical"]
        categorical = self.feature_groups["Categorical"]
        boolean = self.feature_groups["Boolean"]
        datetime_columns = self.feature_groups["DateTime"]
        text_columns = self.feature_groups["Text"]
        mixed_columns = self.feature_groups["Mixed/Inconsistent"]
        unknown_columns = self.feature_groups["Unknown"]

        if numerical:
            transformers.append((
                "numerical",
                self._create_numeric_pipeline(),
                numerical
            ))

        if categorical:
            transformers.append((
                "categorical",
                self._create_categorical_pipeline(),
                categorical
            ))

        if boolean:
            transformers.append((
                "boolean",
                self._create_boolean_pipeline(),
                boolean
            ))

        if datetime_columns:
            transformers.append((
                "datetime",
                self._create_datetime_pipeline(),
                datetime_columns
            ))

        for index, column in enumerate(text_columns):
            transformers.append((
                f"text_{index}",
                self._create_text_pipeline(),
                [column]
            ))

        if mixed_columns:
            transformers.append((
                "mixed",
                self._create_categorical_pipeline(),
                mixed_columns
            ))

        if unknown_columns:
            transformers.append((
                "unknown",
                self._create_categorical_pipeline(),
                unknown_columns
            ))

        self.excluded_columns = (
            self.feature_groups["Identifier"].copy()
        )

        if not transformers:
            raise ValueError(
                "No usable feature columns found for preprocessing."
            )

        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False
        )

        return self.preprocessor

    def fit(self, X, y=None):
        self.build_preprocessor(X)
        self.preprocessor.fit(X, y)

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True

        return self

    def transform(self, X):

        if not hasattr(self, "is_fitted_"):
            raise ValueError(
                "Preprocessor has not been fitted. "
                "Call fit() before transform()."
            )

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "UniversalPreprocessor expects a pandas DataFrame."
            )

        missing_columns = [
            column
            for column in self.feature_names_in_
            if column not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing input columns: {missing_columns}"
            )

        X = X.loc[:, self.feature_names_in_]

        return self.preprocessor.transform(X)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self, input_features=None):

        if not hasattr(self, "is_fitted_"):
            raise ValueError(
                "Preprocessor must be fitted first."
            )

        return self.preprocessor.get_feature_names_out()

    def get_preprocessing_summary(self):

        if not hasattr(self, "is_fitted_"):
            raise ValueError(
                "Preprocessor must be fitted first."
            )

        return {
            "Feature Groups": self.feature_groups,
            "Excluded Identifier Columns": self.excluded_columns,
            "Preprocessing Components": [
                name
                for name, _, _ in self.preprocessor.transformers
            ],
            "Original Feature Count": self.n_features_in_,
            "Processed Feature Count": len(
                self.get_feature_names_out()
            )
        }
