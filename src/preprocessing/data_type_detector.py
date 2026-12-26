import pandas as pd


class DataTypeDetector:

    def __init__(self, dataframe):
        self.df = dataframe.copy()
        self.detection_results = {}

    def is_boolean_column(self, series):
        if pd.api.types.is_bool_dtype(series):
            return True

        values = series.dropna()

        if values.empty:
            return False

        boolean_values = {'y', 'no', 'yes', 'n', 'true', 'false'}
        normalized = set(values.astype(str).str.strip().str.lower())

        return normalized.issubset(boolean_values)

    def is_identifier_column(self, column, series):
        name = str(column).lower().strip()

        identifier_names = {
            'record_id', 'index', 'employee_id', 'customer_id',
            'uuid', 'transaction_id', 'id', 'user_id'
        }

        if name in identifier_names:
            return True

        if name.endswith('_id'):
            return True

        values = series.dropna()

        if len(values) < 5:
            return False

        uniqueness = values.nunique() / len(values)

        string_values = values.astype(str).str.strip()
        contains_spaces = string_values.str.contains(
            r'\s', regex=True
        ).any()

        average_length = string_values.str.len().mean()

        return (
            uniqueness >= 0.98
            and average_length > 12
            and not contains_spaces
        )

    def is_datetime_column(self, column, series):
        if pd.api.types.is_datetime64_any_dtype(series):
            return True

        name = str(column).lower()

        date_keywords = ['date', 'time', 'timestamp', 'dob', 'birth']
        has_date_name = any(keyword in name for keyword in date_keywords)

        values = series.dropna()

        if values.empty:
            return False

        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            return False

        sample = values.astype(str).head(100)

        parsed = pd.to_datetime(
            sample,
            errors='coerce',
            format='mixed'
        )

        parse_ratio = parsed.notna().mean()

        if has_date_name:
            return parse_ratio >= 0.5

        return parse_ratio >= 0.9

    def is_numeric_column(self, series):
        if pd.api.types.is_numeric_dtype(series):
            return True

        values = series.dropna()

        if values.empty:
            return False

        converted = pd.to_numeric(values, errors='coerce')
        numeric_ratio = converted.notna().mean()

        return numeric_ratio >= 0.9

    def is_text_column(self, series):
        values = series.dropna()

        if values.empty:
            return False

        values = values.astype(str)

        average_length = values.str.len().mean()
        unique_ratio = values.nunique() / len(values)

        return (
            average_length >= 30
            or (
                average_length >= 15
                and unique_ratio >= 0.5
            )
        )

    def detect_column_type(self, column):
        series = self.df[column]
        values = series.dropna()

        if values.empty:
            return "Unknown"

        if self.is_identifier_column(column, series):
            return "Identifier"

        if self.is_boolean_column(series):
            return "Boolean"

        if self.is_datetime_column(column, series):
            return "DateTime"

        if self.is_numeric_column(series):
            return "Numerical"

        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            converted = pd.to_numeric(values, errors='coerce')
            numeric_ratio = converted.notna().mean()

            if 0.1 <= numeric_ratio < 0.9:
                return "Mixed/Inconsistent"

        if self.is_text_column(series):
            return "Text"

        return "Categorical"

    def detect_data_types(self):
        results = {}

        for column in self.df.columns:
            results[column] = self.detect_column_type(column)

        self.detection_results = results

        return results

    def get_feature_groups(self):
        if not self.detection_results:
            self.detect_data_types()

        data_types = (
            'Numerical',
            'Categorical',
            'Boolean',
            'DateTime',
            'Text',
            'Identifier',
            'Mixed/Inconsistent',
            'Unknown'
        )

        groups = {data_type: [] for data_type in data_types}

        for column, detected_type in self.detection_results.items():
            groups[detected_type].append(column)

        return groups

    def get_detection_report(self):
        if not self.detection_results:
            self.detect_data_types()

        report = []

        for column, detected_type in self.detection_results.items():
            report.append({
                'Column': column,
                'Original Data Type': str(self.df[column].dtype),
                'Detected Type': detected_type,
                'Missing Values': int(self.df[column].isnull().sum()),
                'Unique Values': int(self.df[column].nunique())
            })

        return pd.DataFrame(report)
