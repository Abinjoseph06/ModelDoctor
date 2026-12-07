import pandas as pd


class DatasetInspector:

    def __init__(self, dataframe):
        self.df = dataframe.copy()

    # 1. Dataset dimensions
    def get_dimensions(self):
        rows, columns = self.df.shape

        return {
            "total_rows": rows,
            "total_columns": columns
        }

    # 2. Column information
    def get_column_information(self):
        information = pd.DataFrame({
            "Column": self.df.columns,
            "Data Type": self.df.dtypes.astype(str).values,
            "Non-Null Count": self.df.notna().sum().values,
            "Missing Values": self.df.isnull().sum().values
        })

        return information

    # 3. Missing value analysis
    def get_missing_values(self):
        missing = self.df.isnull().sum()

        result = pd.DataFrame({
            "Missing Count": missing,
            "Missing Percentage": (
                missing / len(self.df) * 100
            ).round(2)
        })

        return result[result["Missing Count"] > 0]

    # 4. Duplicate detection
    def get_duplicate_count(self):
        return int(self.df.duplicated().sum())

    # 5. Statistical summary
    def get_statistical_summary(self):
        return self.df.describe(include="all").transpose()

    # 6. Dataset preview
    def get_preview(self, rows=10):
        return self.df.head(rows)