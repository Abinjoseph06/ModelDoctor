import pandas as pd
import numpy as np


class DataQualityAnalyzer:

    def __init__(self, dataframe):
        self.df = dataframe.copy()

    # 1. Missing value analysis
    def analyze_missing_values(self):

        missing = self.df.isnull().sum()

        result = pd.DataFrame({
            "Column": missing.index,
            "Missing Count": missing.values,
            "Missing Percentage": (
                missing.values / len(self.df) * 100
            ).round(2)
        })

        return result[result["Missing Count"] > 0]

    # 2. Duplicate detection
    def analyze_duplicates(self):

        return int(self.df.duplicated().sum())

    # 3. Constant column detection
    def detect_constant_columns(self):

        return [
            column
            for column in self.df.columns
            if self.df[column].nunique(dropna=False) <= 1
        ]

    # 4. Outlier detection using IQR
    def detect_outliers(self):

        numeric_columns = self.df.select_dtypes(
            include=np.number
        ).columns

        results = []

        for column in numeric_columns:

            series = self.df[column].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            if iqr == 0:
                continue

            lower_limit = q1 - 1.5 * iqr
            upper_limit = q3 + 1.5 * iqr

            outliers = (
                (series < lower_limit) |
                (series > upper_limit)
            )

            results.append({
                "Column": column,
                "Outlier Count": int(outliers.sum()),
                "Lower Limit": round(float(lower_limit), 2),
                "Upper Limit": round(float(upper_limit), 2)
            })

        return pd.DataFrame(results)

    # 5. Generate overall quality report
    def generate_quality_report(self):

        return {
            "Missing Values": self.analyze_missing_values(),
            "Duplicate Records": self.analyze_duplicates(),
            "Constant Columns": self.detect_constant_columns(),
            "Outlier Analysis": self.detect_outliers()
        }