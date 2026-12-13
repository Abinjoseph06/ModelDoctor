import streamlit as st
import pandas as pd

from src.optimization.optimization_engine import OptimizationEngine


def render_optimization_dashboard(df):

    st.divider()
    st.header("6. Model Optimization & Selection")

    st.write(
        "Train classical machine learning models, optimize "
        "their hyperparameters using Optuna, and automatically "
        "select the better-performing model."
    )

    # ==========================================
    # 1. CONFIGURATION
    # ==========================================

    st.subheader("Optimization Configuration")

    col1, col2 = st.columns(2)

    with col1:

        target_column = st.selectbox(
            "Select Target Column",
            options=df.columns.tolist(),
            key="optimization_target"
        )

        task_type = st.selectbox(
            "Select Machine Learning Task",
            options=["Classification", "Regression"],
            key="optimization_task"
        )

    with col2:

        if task_type == "Classification":

            available_models = [
                "Logistic Regression",
                "Random Forest"
            ]

        else:

            available_models = [
                "Ridge Regression",
                "Random Forest"
            ]

        model_name = st.selectbox(
            "Select Model",
            options=available_models,
            key="optimization_model"
        )

        n_trials = st.slider(
            "Optuna Optimization Trials",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            key="optimization_trials"
        )

    st.info(
        f"Selected task: {task_type} | "
        f"Selected model: {model_name} | "
        f"Optimization trials: {n_trials}"
    )

    # ==========================================
    # 2. RUN OPTIMIZATION
    # ==========================================

    if st.button(
        "Run Model Optimization",
        type="primary",
        key="run_optimization"
    ):

        try:

            with st.spinner(
                "Training models and optimizing hyperparameters..."
            ):

                engine = OptimizationEngine(
                    dataframe=df,
                    target_column=target_column,
                    task_type=task_type.lower(),
                    n_trials=n_trials
                )

                results = engine.optimize_model(
                    model_name=model_name
                )

                st.session_state["optimization_results"] = results

                st.session_state["optimization_config"] = {
                    "target": target_column,
                    "task": task_type,
                    "model": model_name,
                    "trials": n_trials
                }

            st.success(
                "Model optimization completed successfully!"
            )

        except Exception as error:

            st.error(
                f"Optimization failed: {error}"
            )

    # ==========================================
    # 3. DISPLAY RESULTS
    # ==========================================

    if "optimization_results" not in st.session_state:
        return

    results = st.session_state["optimization_results"]
    config = st.session_state["optimization_config"]

    # Avoid showing results from an earlier configuration.
    current_config = {
        "target": target_column,
        "task": task_type,
        "model": model_name,
        "trials": n_trials
    }

    if config != current_config:
        st.warning(
            "Configuration changed. Run optimization again "
            "to generate updated results."
        )
        return

    st.divider()

    # ==========================================
    # 4. CROSS-VALIDATION COMPARISON
    # ==========================================

    st.subheader("Optimization Performance")

    baseline_score = results["Baseline CV Score"]
    optimized_score = results["Optimized CV Score"]

    if task_type == "Regression":

        baseline_display = abs(baseline_score)
        optimized_display = abs(optimized_score)

        metric_name = "Cross-Validation RMSE"

        st.caption(
            "Lower RMSE is better. The engine internally "
            "maximizes negative RMSE during optimization."
        )

    else:

        baseline_display = baseline_score
        optimized_display = optimized_score

        metric_name = "Weighted F1 Score"

        st.caption(
            "Higher weighted F1 score is better."
        )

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

    comparison_df = pd.DataFrame({
        "Model": [
            "Baseline Model",
            "Optimized Model"
        ],
        metric_name: [
            baseline_display,
            optimized_display
        ]
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        comparison_df.set_index("Model")
    )

    # ==========================================
    # 5. BEST HYPERPARAMETERS
    # ==========================================

    st.divider()
    st.subheader("Best Hyperparameters")

    best_parameters = results["Best Parameters"]

    if best_parameters:

        parameter_df = pd.DataFrame(
            list(best_parameters.items()),
            columns=["Hyperparameter", "Optimized Value"]
        )

        st.dataframe(
            parameter_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No optimized hyperparameters were returned."
        )

    # ==========================================
    # 6. AUTOMATIC MODEL SELECTION
    # ==========================================

    st.divider()
    st.subheader("Automatic Model Selection")

    selected_model = results["Selected Model"]

    if selected_model == "Optimized Model":

        st.success(
            "Optuna optimization produced the better "
            "cross-validation result. The optimized model "
            "was selected."
        )

    else:

        st.warning(
            "The optimized model did not outperform the "
            "baseline. The baseline model was retained."
        )

    st.write(
        "**Selected Model:**",
        selected_model
    )

    st.write(
        "**Selection Reason:**",
        results["Selection Reason"]
    )

    # ==========================================
    # 7. TEST SET PERFORMANCE
    # ==========================================

    st.divider()
    st.subheader("Final Test Set Performance")

    st.write(
        "Comparison of baseline, optimized, and selected "
        "models on the held-out test dataset."
    )

    baseline_metrics = results["Baseline Test Metrics"]
    optimized_metrics = results["Optimized Test Metrics"]
    selected_metrics = results["Selected Test Metrics"]

    metrics_df = pd.DataFrame([
        {
            "Model": "Baseline Model",
            **baseline_metrics
        },
        {
            "Model": "Optimized Model",
            **optimized_metrics
        },
        {
            "Model": "Selected Model",
            **selected_metrics
        }
    ])

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # 8. SELECTED MODEL SUMMARY
    # ==========================================

    st.divider()
    st.subheader("Selected Model Summary")

    summary_columns = st.columns(
        len(selected_metrics)
    )

    for column, (metric, value) in zip(
        summary_columns,
        selected_metrics.items()
    ):

        column.metric(
            metric,
            value
        )

    st.success(
        "Optimization, model comparison, and automatic "
        "model selection completed."
    )