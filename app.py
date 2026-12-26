import streamlit as st
import pandas as pd
import logging
import sys

from src.visualization.dashboard import render_optimization_dashboard

from src.diagnostics.data_quality import DataQualityAnalyzer
from src.diagnostics.dataset_inspector import DatasetInspector


# =====================================================
# BACKEND LOGGING CONFIGURATION
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)

logger = logging.getLogger("ModelDoctor")


def log_section(title):
    logger.info("=" * 60)
    logger.info(title)
    logger.info("=" * 60)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ModelDoctor",
    page_icon="🩺",
    layout="wide"
)


# =====================================================
# APPLICATION HEADING
# =====================================================

st.title("🩺 ModelDoctor")

st.subheader(
    "Intelligent Machine Learning Diagnosis & Optimization"
)

st.write(
    "Upload your dataset to identify data quality issues "
    "and understand its structure."
)

st.divider()


# =====================================================
# DATASET UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        log_section("MODELDOCTOR APPLICATION STARTED")

        logger.info(
            "Dataset upload detected: %s",
            uploaded_file.name
        )

        # -------------------------------------------------
        # CSV LOADING
        # -------------------------------------------------

        logger.info("Reading uploaded CSV dataset...")

        df = pd.read_csv(uploaded_file)

        if df.empty:

            logger.warning("Uploaded dataset is empty.")

            st.error("The uploaded dataset is empty.")

        else:

            logger.info("Dataset loaded successfully.")

            logger.info(
                "Dataset dimensions: %s rows x %s columns",
                df.shape[0],
                df.shape[1]
            )

            # -------------------------------------------------
            # DATASET INSPECTION
            # -------------------------------------------------

            log_section("DATASET INSPECTION")

            logger.info("Initializing DatasetInspector...")

            doctor = DatasetInspector(df)

            logger.info("Initializing DataQualityAnalyzer...")

            quality_doctor = DataQualityAnalyzer(df)

            dimensions = doctor.get_dimensions()

            logger.info(
                "Total rows: %s",
                dimensions["total_rows"]
            )

            logger.info(
                "Total columns: %s",
                dimensions["total_columns"]
            )

            logger.info(
                "Missing values: %s",
                int(df.isnull().sum().sum())
            )

            logger.info(
                "Duplicate records: %s",
                doctor.get_duplicate_count()
            )

            st.success("Dataset uploaded successfully!")

            # -------------------------------------------------
            # DATASET METRICS
            # -------------------------------------------------

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Rows",
                dimensions["total_rows"]
            )

            col2.metric(
                "Total Columns",
                dimensions["total_columns"]
            )

            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

            col4.metric(
                "Duplicate Records",
                doctor.get_duplicate_count()
            )

            st.divider()

            # -------------------------------------------------
            # DATASET PREVIEW
            # -------------------------------------------------

            logger.info("Generating dataset preview...")

            st.header("1. Dataset Preview")

            st.dataframe(
                doctor.get_preview(),
                use_container_width=True
            )

            # -------------------------------------------------
            # COLUMN INFORMATION
            # -------------------------------------------------

            logger.info("Analyzing column information...")

            st.header("2. Column Information")

            st.dataframe(
                doctor.get_column_information(),
                use_container_width=True
            )

            # -------------------------------------------------
            # MISSING VALUE ANALYSIS
            # -------------------------------------------------

            logger.info("Performing missing-value analysis...")

            st.header("3. Missing Value Analysis")

            missing = doctor.get_missing_values()

            if missing.empty:

                logger.info("No missing values detected.")

                st.success("No missing values detected.")

            else:

                logger.warning("Missing values detected.")

                st.warning("Missing values detected.")

                st.dataframe(
                    missing,
                    use_container_width=True
                )

            # -------------------------------------------------
            # STATISTICAL SUMMARY
            # -------------------------------------------------

            logger.info("Generating statistical summary...")

            st.header("4. Statistical Summary")

            st.dataframe(
                doctor.get_statistical_summary(),
                use_container_width=True
            )

            # -------------------------------------------------
            # DATA QUALITY DIAGNOSIS
            # -------------------------------------------------

            log_section("DATA QUALITY DIAGNOSIS")

            st.divider()

            st.header("5. Data Quality Diagnosis")

            logger.info(
                "Generating data quality report..."
            )

            quality_report = (
                quality_doctor.generate_quality_report()
            )

            # Missing Value Diagnosis

            st.subheader("Missing Value Diagnosis")

            if quality_report["Missing Values"].empty:

                logger.info(
                    "Missing-value diagnosis: No issues found."
                )

                st.success("No missing values detected.")

            else:

                logger.warning(
                    "Missing-value diagnosis: Issues detected."
                )

                st.warning("Missing values detected.")

                st.dataframe(
                    quality_report["Missing Values"],
                    use_container_width=True
                )

            # Duplicate Record Diagnosis

            st.subheader("Duplicate Record Diagnosis")

            duplicate_count = quality_report[
                "Duplicate Records"
            ]

            logger.info(
                "Duplicate records identified: %s",
                duplicate_count
            )

            st.metric(
                "Duplicate Records",
                duplicate_count
            )

            # Constant Column Diagnosis

            st.subheader("Constant Column Diagnosis")

            constant_columns = quality_report[
                "Constant Columns"
            ]

            if constant_columns:

                logger.warning(
                    "Constant columns detected: %s",
                    constant_columns
                )

                st.warning("Constant columns detected.")

                st.write(constant_columns)

            else:

                logger.info("No constant columns detected.")

                st.success("No constant columns detected.")

            # Outlier Analysis

            st.subheader("Outlier Analysis")

            outlier_analysis = quality_report[
                "Outlier Analysis"
            ]

            if outlier_analysis.empty:

                logger.info(
                    "No numerical outlier analysis available."
                )

                st.info("No outlier analysis available.")

            else:

                logger.info(
                    "Outlier analysis completed."
                )

                st.dataframe(
                    outlier_analysis,
                    use_container_width=True
                )

            st.success(
                "Dataset inspection and initial data quality "
                "diagnosis completed successfully."
            )

            # -------------------------------------------------
            # MODEL OPTIMIZATION DASHBOARD
            # -------------------------------------------------

            log_section("MODEL OPTIMIZATION DASHBOARD")

            logger.info(
                "Starting ModelDoctor optimization dashboard..."
            )

            render_optimization_dashboard(df)

            logger.info(
                "ModelDoctor dashboard execution completed."
            )

            log_section("MODELDOCTOR EXECUTION COMPLETED")

    except Exception as error:

        logger.exception(
            "ModelDoctor encountered an unexpected error."
        )

        st.error(
            f"Unable to inspect the dataset: {error}"
        )

else:

    st.info(
        "Please upload a CSV file to begin dataset inspection."
    )