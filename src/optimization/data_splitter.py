import pandas as pd

from sklearn.model_selection import train_test_split


class SharedDataSplitter:

    def __init__(
        self,
        dataframe,
        target_column,
        task_type="auto",
        test_size=0.2,
        random_state=42
    ):

        self.dataframe = dataframe.copy()
        self.target_column = target_column
        self.task_type = task_type
        self.test_size = test_size
        self.random_state = random_state

        if target_column not in self.dataframe.columns:
            raise ValueError(
                f"Target column '{target_column}' was not found."
            )

        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        # Remove rows with missing target values
        self.dataframe = self.dataframe.dropna(
            subset=[target_column]
        ).copy()

        if self.dataframe.empty:
            raise ValueError(
                "No rows remain after removing missing target values."
            )

        # Separate features and target
        self.X = self.dataframe.drop(
            columns=[target_column]
        )

        self.y = self.dataframe[target_column]

        if self.X.empty or self.X.shape[1] == 0:
            raise ValueError(
                "The dataset contains no usable feature columns."
            )

        # Detect task type if required
        if self.task_type == "auto":
            self.task_type = self.detect_task_type()

        if self.task_type not in ["classification", "regression"]:
            raise ValueError(
                "task_type must be classification or regression."
            )

    def detect_task_type(self):

        if (
            self.y.dtype == "object"
            or self.y.dtype == "bool"
            or self.y.nunique() <= 20
        ):
            return "classification"

        return "regression"

    def create_split(self):

        stratify_data = None

        if self.task_type == "classification":

            class_counts = self.y.value_counts()

            if class_counts.min() < 2:
                raise ValueError(
                    "Stratified splitting requires at least "
                    "two samples in every target class."
                )

            number_of_classes = self.y.nunique()
            test_rows = int(len(self.y) * self.test_size)
            train_rows = len(self.y) - test_rows

            if (
                test_rows < number_of_classes
                or train_rows < number_of_classes
            ):
                raise ValueError(
                    "The dataset is too small for a stratified "
                    "train/test split with the selected test size."
                )

            stratify_data = self.y

        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_data
        )

        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "task_type": self.task_type,
            "target_column": self.target_column,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "total_rows": len(self.dataframe)
        }