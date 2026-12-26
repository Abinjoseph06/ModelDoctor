import logging
import pandas as pd

from sklearn.model_selection import train_test_split


logger = logging.getLogger("ModelDoctor")


class SharedDataSplitter:

    def __init__(
        self,
        dataframe,
        target_column,
        task_type="auto",
        test_size=0.2,
        random_state=42
    ):

        logger.info("Initializing SharedDataSplitter.")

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
            raise ValueError(
                "test_size must be between 0 and 1."
            )

        # -------------------------------------------------
        # REMOVE ROWS WITH MISSING TARGET VALUES
        # -------------------------------------------------

        original_rows = len(self.dataframe)

        self.dataframe = self.dataframe.dropna(
            subset=[target_column]
        ).copy()

        removed_rows = original_rows - len(self.dataframe)

        if removed_rows:
            logger.info(
                "Removed %d rows with missing target values.",
                removed_rows
            )

        if self.dataframe.empty:
            raise ValueError(
                "No rows remain after removing missing target values."
            )

        # -------------------------------------------------
        # SEPARATE FEATURES AND TARGET
        # -------------------------------------------------

        self.X = self.dataframe.drop(
            columns=[target_column]
        )

        self.y = self.dataframe[target_column]

        if self.X.empty or self.X.shape[1] == 0:
            raise ValueError(
                "The dataset contains no usable feature columns."
            )

        # -------------------------------------------------
        # DETECT TASK TYPE
        # -------------------------------------------------

        if self.task_type == "auto":

            self.task_type = self.detect_task_type()

        if self.task_type not in [
            "classification",
            "regression"
        ]:

            raise ValueError(
                "task_type must be classification or regression."
            )

        logger.info(
            "Task type detected: %s",
            self.task_type
        )

        # -------------------------------------------------
        # CREATE AND STORE SHARED SPLIT
        # -------------------------------------------------

        split = self.create_split()

        # Store split as object attributes.
        # Required by TrainingEngine,
        # InterventionEngine and OptimizationEngine.

        self.X_train = split["X_train"]
        self.X_test = split["X_test"]

        self.y_train = split["y_train"]
        self.y_test = split["y_test"]

        # Preserve dictionary access.
        self.split = split

        logger.info(
            "Shared split created successfully."
        )

        logger.info(
            "Training rows: %d | Testing rows: %d",
            len(self.X_train),
            len(self.X_test)
        )

    # =====================================================
    # TASK DETECTION
    # =====================================================

    def detect_task_type(self):

        if (
            pd.api.types.is_object_dtype(self.y)
            or pd.api.types.is_string_dtype(self.y)
            or pd.api.types.is_bool_dtype(self.y)
            or self.y.nunique() <= 20
        ):

            return "classification"

        return "regression"

    # =====================================================
    # CREATE TRAIN / TEST SPLIT
    # =====================================================

    def create_split(self):

        logger.info(
            "Creating train/test split."
        )

        stratify_data = None

        # -------------------------------------------------
        # CLASSIFICATION STRATIFICATION
        # -------------------------------------------------

        if self.task_type == "classification":

            class_counts = self.y.value_counts()

            if class_counts.min() < 2:

                raise ValueError(
                    "Stratified splitting requires at least "
                    "two samples in every target class."
                )

            number_of_classes = self.y.nunique()

            test_rows = int(
                len(self.y) * self.test_size
            )

            train_rows = (
                len(self.y) - test_rows
            )

            if (
                test_rows < number_of_classes
                or train_rows < number_of_classes
            ):

                raise ValueError(
                    "The dataset is too small for a stratified "
                    "train/test split with the selected test size."
                )

            stratify_data = self.y

        # -------------------------------------------------
        # TRAIN / TEST SPLIT
        # -------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(

            self.X,

            self.y,

            test_size=self.test_size,

            random_state=self.random_state,

            stratify=stratify_data

        )

        # -------------------------------------------------
        # RETURN SHARED SPLIT
        # -------------------------------------------------

        split = {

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

        logger.info(
            "Train/test split completed."
        )

        return split