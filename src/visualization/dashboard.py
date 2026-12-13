import streamlit as st
import pandas as pd

from src.visualization.explainability_engine import ExplainabilityEngine
from src.models.training_engine import MLTrainingEngine
from src.optimization.intervention_engine import InterventionEngine
from src.optimization.optimization_engine import OptimizationEngine


def render_optimization_dashboard(df):

    st.divider()
    st.header("6. ModelDoctor: Diagnosis, Intervention & Training")

    st.write(
        "ModelDoctor evaluates dataset quality interventions using "
        "cross-validation, applies selected interventions to the "
        "training data, and compares classical machine learning "
        "algorithms."
    )

    # =====================================================
    # 1. CONFIGURATION
    # =====================================================

    st.subheader("Model Configuration")

    col1, col2 = st.columns(2)

    with col1:

        target_column = st.selectbox(
            "Select Target Column",
            options=df.columns.tolist(),
            key="automatic_target"
        )

    with col2:

        task_type = st.selectbox(
            "Task Type",
            options=["Auto", "Classification", "Regression"],
            key="automatic_task"
        )

    n_trials = st.slider(
        "Optuna Optimization Trials",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        key="automatic_trials"
    )

    detected_task_type = (
        "auto" if task_type == "Auto"
        else task_type.lower()
    )

    st.info(
        "The system will select data interventions and ML algorithms "
        "automatically using cross-validation."
    )

    # =====================================================
    # 2. COMPLETE DIAGNOSIS AND TRAINING WORKFLOW
    # =====================================================

    if st.button(
        "Run Complete ModelDoctor Analysis",
        type="primary",
        key="run_complete_modeldoctor"
    ):

        try:

            with st.spinner(
                "Running data intervention selection..."
            ):

                # -----------------------------------------
                # STEP 1: INTERVENTION ENGINE
                # -----------------------------------------

                intervention_engine = InterventionEngine(
                    dataframe=df,
                    target_column=target_column,
                    task_type=detected_task_type
                )

                intervention_config = (
                    intervention_engine.select_intervention_config()
                )

                shared_split = intervention_engine.shared_split

            with st.spinner(
                "Applying selected interventions and training models..."
            ):

                # -----------------------------------------
                # STEP 2: TRAINING ENGINE
                # -----------------------------------------

                training_engine = MLTrainingEngine(
                    dataframe=df,
                    target_column=target_column,
                    task_type=intervention_config["task_type"],
                    shared_split=shared_split,
                    intervention_config=intervention_config
                )

                training_results = training_engine.train_models()

            # ---------------------------------------------
            # STEP 3: SAVE RESULTS
            # ---------------------------------------------

            st.session_state["complete_modeldoctor_results"] = {

                "target": target_column,

                "task": intervention_config["task_type"],

                "intervention_config": intervention_config,

                "intervention_engine": intervention_engine,

                "training_results": training_results,

                "applied_interventions": (
                    training_engine.applied_interventions
                )

            }

            # Clear results from previous runs.
            st.session_state.pop(
                "integrated_optuna_results",
                None
            )

            st.session_state.pop(
                "modeldoctor_explainability",
                None
            )

            st.success(
                "ModelDoctor diagnosis, intervention selection "
                "and model training completed successfully!"
            )

        except Exception as error:

            st.error(
                f"ModelDoctor analysis failed: {error}"
            )

            st.exception(error)

    # =====================================================
    # 3. DISPLAY RESULTS
    # =====================================================

    if "complete_modeldoctor_results" not in st.session_state:
        return

    saved = st.session_state[
        "complete_modeldoctor_results"
    ]

    if saved["target"] != target_column:

        st.warning(
            "The selected target has changed. Run the analysis again."
        )

        return

    if (
        task_type != "Auto"
        and saved["task"] != detected_task_type
    ):

        st.warning(
            "The selected task type has changed. Run the analysis again."
        )

        return

    intervention_config = saved["intervention_config"]

    training_results = saved["training_results"]

    detected_task = saved["task"]

    # =====================================================
    # 4. TASK DETECTION
    # =====================================================

    st.divider()
    st.subheader("4. Automatic Task Detection")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Detected Task",
        detected_task.capitalize()
    )

    col2.metric(
        "Training Records",
        len(training_results["X_train"])
    )

    col3.metric(
        "Testing Records",
        len(training_results["X_test"])
    )

    st.write(
        f"**Target Column:** {target_column}"
    )

    # =====================================================
    # 5. INTERVENTION SELECTION
    # =====================================================

    st.divider()
    st.header("5. Data Intervention Analysis")

    st.write(
        "The following interventions were evaluated using "
        "cross-validation on the training partition."
    )

    evaluation_results = intervention_config[
        "evaluation_results"
    ]

    st.dataframe(
        evaluation_results,
        use_container_width=True,
        hide_index=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baseline CV Score",
        f"{intervention_config['baseline_cv_score']:.4f}"
    )

    col2.metric(
        "Final CV Score",
        f"{intervention_config['final_cv_score']:.4f}"
    )

    col3.metric(
        "CV Improvement",
        f"{intervention_config['cv_improvement']:+.4f}"
    )

    # =====================================================
    # 6. SELECTED INTERVENTION CONFIGURATION
    # =====================================================

    st.subheader("6. Selected Intervention Configuration")

    config_rows = [

        {
            "Intervention": "Missing Value Treatment",
            "Selected Configuration": (
                intervention_config["imputation_strategy"]
            )
        },

        {
            "Intervention": "IQR Outlier Clipping",
            "Selected Configuration": (
                "Enabled"
                if intervention_config["clip_outliers"]
                else "Disabled"
            )
        },

        {
            "Intervention": "Duplicate Removal",
            "Selected Configuration": (
                "Enabled"
                if intervention_config["remove_duplicates"]
                else "Disabled"
            )
        },

        {
            "Intervention": "Constant Feature Removal",
            "Selected Configuration": (
                ", ".join(
                    intervention_config["constant_features"]
                )
                if intervention_config["remove_constant_features"]
                else "Not required"
            )
        },

        {
            "Intervention": "Class Imbalance Handling",
            "Selected Configuration": (
                intervention_config["resampling"]
            )
        }

    ]

    st.dataframe(
        pd.DataFrame(config_rows),
        use_container_width=True,
        hide_index=True
    )

    selected_interventions = intervention_config[
        "selected_interventions"
    ]

    if selected_interventions:

        st.success(
            "Selected interventions: "
            + ", ".join(selected_interventions)
        )

    else:

        st.info(
            "No corrective intervention improved the baseline "
            "CV score. The baseline configuration was retained."
        )

    # =====================================================
    # 7. APPLIED TRAINING INTERVENTIONS
    # =====================================================

    st.subheader("7. Interventions Applied During Training")

    applied_interventions = saved[
        "applied_interventions"
    ]

    if applied_interventions:

        for intervention in applied_interventions:
            st.write(f"- {intervention}")

    else:

        st.info(
            "No row-removal or feature-removal interventions "
            "were necessary. The selected preprocessing "
            "configuration will still be used during training."
        )

    st.caption(
        "Imputation, scaling, encoding and outlier clipping are "
        "fitted inside the model pipeline. Resampling, when selected, "
        "is performed within the training folds."
    )

    # =====================================================
    # 8. ALGORITHM COMPARISON
    # =====================================================

    st.divider()
    st.header("8. Automatic ML Algorithm Comparison")

    st.write(
        "The following algorithms were trained using the selected "
        "intervention configuration."
    )

    ranking_df = training_results["results"].copy()

    st.dataframe(
        ranking_df,
        use_container_width=True,
        hide_index=True
    )

    if detected_task == "classification":

        ranking_metric = "CV F1 Score"

        st.caption(
            "Algorithms are ranked by weighted F1 cross-validation. "
            "Higher scores indicate better performance."
        )

    else:

        ranking_metric = "CV RMSE"

        st.caption(
            "Algorithms are ranked by cross-validation RMSE. "
            "Lower scores indicate better performance."
        )

    if ranking_metric in ranking_df.columns:

        chart_df = ranking_df[
            ["Model", ranking_metric]
        ].set_index("Model")

        st.bar_chart(chart_df)

    # =====================================================
    # 9. BEST MODEL
    # =====================================================

    st.divider()
    st.subheader("9. Selected Machine Learning Model")

    best_model_name = training_results["best_model_name"]

    st.success(
        f"Best Model: {best_model_name}"
    )

    st.write(
        "The selected model was ranked using cross-validation "
        "performance on the training partition."
    )

    # =====================================================
    # 10. FINAL TEST PERFORMANCE
    # =====================================================

    st.divider()
    st.subheader("10. Final Test Set Performance")

    st.write(
        "These metrics evaluate the selected intervention-aware "
        "models on the held-out test partition."
    )

    best_row = ranking_df[
        ranking_df["Model"] == best_model_name
    ].iloc[0]

    if detected_task == "classification":

        metric_names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

    else:

        metric_names = [
            "MAE",
            "RMSE",
            "R2 Score"
        ]

    metric_columns = st.columns(len(metric_names))

    for index, metric in enumerate(metric_names):

        metric_columns[index].metric(
            f"Test {metric}",
            f"{best_row[f'Test {metric}']:.4f}"
        )

    # =====================================================
    # 11. MODEL EXPLAINABILITY
    # =====================================================

    st.divider()
    st.header("11. Model Explainability")

    st.write(
        "Understand how the selected machine learning model "
        "uses input features through Permutation Feature Importance "
        "and SHAP explanations."
    )

    if st.button(
        "Generate Model Explanations",
        key="generate_model_explanations"
    ):

        try:

            with st.spinner(
                "Generating permutation importance and SHAP explanations..."
            ):

                explainability_engine = ExplainabilityEngine(
                    trained_model=training_results["best_model"],
                    X_train=training_results["X_train"],
                    X_test=training_results["X_test"],
                    task_type=detected_task
                )

                explainability_engine.set_test_target(
                    training_results["y_test"]
                )

                # -----------------------------------------
                # PERMUTATION FEATURE IMPORTANCE
                # -----------------------------------------

                permutation_results = (
                    explainability_engine.calculate_permutation_importance()
                )

                # -----------------------------------------
                # GLOBAL SHAP EXPLANATION
                # -----------------------------------------

                global_shap_results = (
                    explainability_engine.generate_global_explanation(
                        sample_size=min(
                            20,
                            len(training_results["X_test"])
                        )
                    )
                )

                # -----------------------------------------
                # LOCAL SHAP EXPLANATION
                # -----------------------------------------

                local_shap_results = (
                    explainability_engine.explain_predictions(
                        sample_size=min(
                            5,
                            len(training_results["X_test"])
                        )
                    )
                )

                # -----------------------------------------
                # SAVE EXPLANATIONS
                # -----------------------------------------

                st.session_state[
                    "modeldoctor_explainability"
                ] = {

                    "target": target_column,

                    "model": best_model_name,

                    "permutation": permutation_results,

                    "global_shap": global_shap_results,

                    "local_shap": local_shap_results

                }

            st.success(
                "Model explanations generated successfully!"
            )

        except Exception as error:

            st.error(
                f"Explainability generation failed: {error}"
            )

            st.exception(error)

    # =====================================================
    # DISPLAY EXPLAINABILITY RESULTS
    # =====================================================

    if "modeldoctor_explainability" in st.session_state:

        explanation = st.session_state[
            "modeldoctor_explainability"
        ]

        if (
            explanation["target"] == target_column
            and explanation["model"] == best_model_name
        ):

            # ---------------------------------------------
            # PERMUTATION IMPORTANCE
            # ---------------------------------------------

            st.subheader("Permutation Feature Importance")

            st.write(
                "Measures how much model performance changes "
                "when each feature is randomly shuffled. "
                "A larger positive value indicates greater "
                "importance to model performance."
            )

            permutation_df = explanation["permutation"]

            st.dataframe(
                permutation_df,
                use_container_width=True,
                hide_index=True
            )

            if not permutation_df.empty:

                permutation_chart = permutation_df.set_index(
                    "Feature"
                )[["Importance"]]

                st.bar_chart(permutation_chart)

            st.divider()

            # ---------------------------------------------
            # GLOBAL SHAP
            # ---------------------------------------------

            st.subheader("Global SHAP Explanation")

            st.write(
                "Shows the average absolute SHAP contribution "
                "of each feature across the explained test samples."
            )

            global_shap_df = explanation["global_shap"]

            st.dataframe(
                global_shap_df,
                use_container_width=True,
                hide_index=True
            )

            if not global_shap_df.empty:

                shap_chart = global_shap_df.set_index(
                    "Feature"
                )[["Mean Absolute SHAP Value"]]

                st.bar_chart(shap_chart)

            st.divider()

            # ---------------------------------------------
            # LOCAL SHAP
            # ---------------------------------------------

            st.subheader("Individual Prediction Explanations")

            st.write(
                "The following table shows the absolute SHAP "
                "contribution of each feature for individual "
                "test predictions."
            )

            local_shap_df = explanation["local_shap"]

            st.dataframe(
                local_shap_df,
                use_container_width=True
            )

            st.caption(
                "These SHAP values represent feature contribution "
                "magnitudes. They do not show whether a feature "
                "increases or decreases the prediction."
            )

    # =====================================================
    # 12. MODEL TRAINING SUMMARY
    # =====================================================

    st.divider()
    st.header("12. ModelDoctor Diagnosis Summary")

    st.write(f"- Target variable: **{target_column}**")

    st.write(f"- Detected task: **{detected_task}**")

    st.write(
        f"- Selected algorithm: **{best_model_name}**"
    )

    st.write(
        f"- Baseline CV score: "
        f"**{intervention_config['baseline_cv_score']:.4f}**"
    )

    st.write(
        f"- Final intervention CV score: "
        f"**{intervention_config['final_cv_score']:.4f}**"
    )

    st.write(
        f"- Training records: **{len(training_results['X_train'])}**"
    )

    st.write(
        f"- Testing records: **{len(training_results['X_test'])}**"
    )

    st.success(
        "Data intervention selection and classical ML model "
        "training completed successfully."
    )

    # =====================================================
    # 13. SEPARATE OPTUNA OPTIMIZATION
    # =====================================================

    st.divider()
    st.header("13. Hyperparameter Optimization")

    st.warning(
        "Optuna currently operates on the original uploaded dataset "
        "using its own train/test split. It does not yet consume the "
        "selected intervention configuration or the shared split. "
        "This is a separate optimization experiment."
    )

    if st.button(
        "Run Optuna Optimization",
        key="run_integrated_optuna"
    ):

        try:

            with st.spinner(
                "Running Optuna hyperparameter optimization..."
            ):

                if detected_task == "classification":

                    compatible_models = [
                        "Logistic Regression",
                        "Random Forest"
                    ]

                    fallback_model = "Random Forest"

                else:

                    compatible_models = [
                        "Ridge Regression",
                        "Random Forest Regressor",
                        "Random Forest"
                    ]

                    fallback_model = "Random Forest"

                if best_model_name == "Random Forest Regressor":

                    optuna_model = "Random Forest"

                elif best_model_name == "Ridge Regression":

                    optuna_model = "Ridge Regression"

                elif best_model_name in compatible_models:

                    optuna_model = best_model_name

                else:

                    optuna_model = fallback_model

                optimization_engine = OptimizationEngine(
                    dataframe=df,
                    target_column=target_column,
                    task_type=detected_task,
                    n_trials=n_trials
                )

                optimization_results = (
                    optimization_engine.optimize_model(
                        model_name=optuna_model
                    )
                )

                st.session_state[
                    "integrated_optuna_results"
                ] = {

                    "target": target_column,

                    "trials": n_trials,

                    "model": optuna_model,

                    "results": optimization_results

                }

        except Exception as error:

            st.error(
                f"Optuna optimization failed: {error}"
            )

            st.exception(error)

    # =====================================================
    # 14. DISPLAY OPTUNA RESULTS
    # =====================================================

    if "integrated_optuna_results" in st.session_state:

        optuna_saved = st.session_state[
            "integrated_optuna_results"
        ]

        if (
            optuna_saved["target"] == target_column
            and optuna_saved["trials"] == n_trials
        ):

            optuna_results = optuna_saved["results"]

            st.subheader("Optuna Results")

            st.write(
                f"**Optimized Algorithm:** {optuna_saved['model']}"
            )

            baseline_score = optuna_results[
                "Baseline CV Score"
            ]

            optimized_score = optuna_results[
                "Optimized CV Score"
            ]

            if detected_task == "regression":

                baseline_display = abs(baseline_score)

                optimized_display = abs(optimized_score)

                metric_name = "Cross-Validation RMSE"

            else:

                baseline_display = baseline_score

                optimized_display = optimized_score

                metric_name = "Weighted F1 Score"

            col1, col2 = st.columns(2)

            col1.metric(
                "Baseline CV Score",
                f"{baseline_display:.4f}"
            )

            col2.metric(
                "Optimized CV Score",
                f"{optimized_display:.4f}",
                delta=round(
                    optimized_display - baseline_display,
                    4
                )
            )

            st.write("**Best Hyperparameters**")

            best_parameters = optuna_results[
                "Best Parameters"
            ]

            if best_parameters:

                parameter_df = pd.DataFrame(
                    list(best_parameters.items()),
                    columns=[
                        "Hyperparameter",
                        "Optimized Value"
                    ]
                )

                st.dataframe(
                    parameter_df,
                    use_container_width=True,
                    hide_index=True
                )

            st.write(
                "**Selected Model:**",
                optuna_results["Selected Model"]
            )

            st.write(
                "**Selection Reason:**",
                optuna_results["Selection Reason"]
            )

            st.write("**Test Set Metrics**")

            test_comparison = pd.DataFrame([

                {
                    "Model": "Baseline",
                    **optuna_results["Baseline Test Metrics"]
                },

                {
                    "Model": "Optimized",
                    **optuna_results["Optimized Test Metrics"]
                },

                {
                    "Model": "Selected",
                    **optuna_results["Selected Test Metrics"]
                }

            ])

            st.dataframe(
                test_comparison,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"Optimization CV metric: {metric_name}. "
                "These results belong to the separate Optuna experiment."
            )