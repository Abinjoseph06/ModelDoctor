import streamlit as st
import pandas as pd
from src.visualization.dashboard import render_optimization_dashboard

from src.diagnostics.data_quality import DataQualityAnalyzer
from src.diagnostics.dataset_inspector import DatasetInspector

# Page configuration
st.set_page_config(
    page_title="ModelDoctor",
    page_icon="🩺",
    layout="wide"
)

# Application heading
st.title("🩺 ModelDoctor")
st.subheader("Intelligent Machine Learning Diagnosis & Optimization")

st.write(
    "Upload your dataset to identify data quality issues "
    "and understand its structure."
)

st.divider()

# Dataset upload
uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded dataset is empty.")

        else:
            doctor = DatasetInspector(df)
            quality_doctor = DataQualityAnalyzer(df)

            dimensions = doctor.get_dimensions()

            st.success("Dataset uploaded successfully!")

            # Dataset metrics
            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Rows", dimensions["total_rows"])
            col2.metric("Total Columns", dimensions["total_columns"])
            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )
            col4.metric(
                "Duplicate Records",
                doctor.get_duplicate_count()
            )

            st.divider()

            # Dataset preview
            st.header("1. Dataset Preview")
            st.dataframe(
                doctor.get_preview(),
                use_container_width=True
            )

            # Column information
            st.header("2. Column Information")
            st.dataframe(
                doctor.get_column_information(),
                use_container_width=True
            )

            # Missing value analysis
            st.header("3. Missing Value Analysis")

            missing = doctor.get_missing_values()

            if missing.empty:
                st.success("No missing values detected.")

            else:
                st.warning("Missing values detected.")
                st.dataframe(
                    missing,
                    use_container_width=True
                )

            # Statistical summary
            st.header("4. Statistical Summary")
            st.dataframe(
                doctor.get_statistical_summary(),
                use_container_width=True
            )

            # Data Quality Diagnosis
            st.divider()
            st.header("5. Data Quality Diagnosis")

            quality_report = quality_doctor.generate_quality_report()

            # Missing Value Diagnosis
            st.subheader("Missing Value Diagnosis")

            if quality_report["Missing Values"].empty:
                st.success("No missing values detected.")
            else:
                st.warning("Missing values detected.")
                st.dataframe(
                    quality_report["Missing Values"],
                    use_container_width=True
                )

            # Duplicate Record Diagnosis
            st.subheader("Duplicate Record Diagnosis")

            st.metric(
                "Duplicate Records",
                quality_report["Duplicate Records"]
            )

            # Constant Column Diagnosis
            st.subheader("Constant Column Diagnosis")

            if quality_report["Constant Columns"]:
                st.warning("Constant columns detected.")
                st.write(quality_report["Constant Columns"])
            else:
                st.success("No constant columns detected.")

            # Outlier Analysis
            st.subheader("Outlier Analysis")

            if quality_report["Outlier Analysis"].empty:
                st.info("No outlier analysis available.")
            else:
                st.dataframe(
                    quality_report["Outlier Analysis"],
                    use_container_width=True
                )

            st.success(
                "Dataset inspection and initial data quality diagnosis completed successfully."
            )
            # Model Optimization Dashboard
            render_optimization_dashboard(df)

    except Exception as error:
        st.error(f"Unable to inspect the dataset: {error}")

else:
    st.info("Please upload a CSV file to begin dataset inspection.")