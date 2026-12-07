import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder


class FeatureAnalyzer:

    def __init__(self, dataframe):
        self.df = dataframe.copy()

    # 1. Correlation analysis
    def analyze_correlation(self):

        numeric_df = self.df.select_dtypes(include=np.number)

        if numeric_df.shape[1] < 2:
            return pd.DataFrame()

        return numeric_df.corr()

    # 2. Highly correlated feature detection
    def detect_redundant_features(self, threshold=0.85):

        correlation = self.analyze_correlation()

        if correlation.empty:
            return pd.DataFrame()

        upper_triangle = correlation.where(
            np.triu(
                np.ones(correlation.shape),
                k=1
            ).astype(bool)
        )

        redundant = []

        for column in upper_triangle.columns:
            for row in upper_triangle.index:

                value = upper_triangle.loc[row, column]

                if pd.notna(value) and abs(value) >= threshold:

                    redundant.append({
                        "Feature 1": row,
                        "Feature 2": column,
                        "Correlation": round(float(value), 3)
                    })

        return pd.DataFrame(redundant)

    # 3. Feature importance
    def calculate_feature_importance(self, target_column, task_type):

        if target_column not in self.df.columns:
            raise ValueError("Target column not found.")

        data = self.df.dropna(subset=[target_column]).copy()

        X = data.drop(columns=[target_column])
        y = data[target_column]

        if y.nunique() < 2:
            raise ValueError("Target column must contain at least two unique values.")

        if task_type == "classification":
            if y.nunique() < 20:
                y = LabelEncoder().fit_transform(y)
            else:
                raise ValueError(
                    "Target has too many unique values for this classification analysis."
                )

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced"
            )

        elif task_type == "regression":

            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError(
                    "Regression target must be numerical."
                )

            model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

        else:
            raise ValueError(
                "Task type must be classification or regression."
            )

        X = pd.get_dummies(X, dummy_na=True)

        if X.empty:
            raise ValueError("No usable input features found.")

        X = X.replace([np.inf, -np.inf], np.nan)

        X = X.fillna(X.median())

        model.fit(X, y)

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        })

        return importance.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

    # 4. Feature distribution
    def analyze_feature_distribution(self):

        numeric_df = self.df.select_dtypes(include=np.number)

        if numeric_df.empty:
            return pd.DataFrame()

        result = pd.DataFrame({
            "Mean": numeric_df.mean(),
            "Median": numeric_df.median(),
            "Standard Deviation": numeric_df.std(),
            "Minimum": numeric_df.min(),
            "Maximum": numeric_df.max(),
            "Skewness": numeric_df.skew()
        })

        return result.round(3)