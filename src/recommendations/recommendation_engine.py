class RecommendationEngine:

    def __init__(
        self,
        quality_report=None,
        redundant_features=None,
        performance_report=None,
        task_type=None
    ):

        self.quality_report = quality_report or {}
        self.redundant_features = redundant_features
        self.performance_report = performance_report
        self.task_type = task_type

    # 1. Data quality recommendations
    def analyze_data_quality(self):

        recommendations = []

        missing = self.quality_report.get("Missing Values")

        if missing is not None and not missing.empty:

            for _, row in missing.iterrows():

                column = row["Column"]
                percentage = row["Missing Percentage"]

                if percentage < 5:
                    action = "Consider median or mode imputation."

                elif percentage < 30:
                    action = "Evaluate suitable imputation methods."

                else:
                    action = (
                        "Investigate the missingness pattern. "
                        "Consider whether the feature is reliable."
                    )

                recommendations.append({
                    "Category": "Missing Values",
                    "Issue": f"Missing data in {column}",
                    "Recommendation": action,
                    "Priority": "High" if percentage >= 30 else "Medium"
                })

        duplicates = self.quality_report.get("Duplicate Records", 0)

        if duplicates > 0:

            recommendations.append({
                "Category": "Duplicates",
                "Issue": f"{duplicates} duplicate records detected",
                "Recommendation": (
                    "Review duplicate records and remove only "
                    "confirmed accidental duplicates."
                ),
                "Priority": "Medium"
            })

        constant_columns = self.quality_report.get("Constant Columns", [])

        for column in constant_columns:

            recommendations.append({
                "Category": "Constant Features",
                "Issue": f"{column} contains a constant value",
                "Recommendation": (
                    "Consider removing this feature because "
                    "it provides no variation."
                ),
                "Priority": "Medium"
            })

        outliers = self.quality_report.get("Outlier Analysis")

        if outliers is not None and not outliers.empty:

            for _, row in outliers.iterrows():

                if row["Outlier Count"] > 0:

                    recommendations.append({
                        "Category": "Outliers",
                        "Issue": (
                            f"{row['Outlier Count']} potential outliers "
                            f"in {row['Column']}"
                        ),
                        "Recommendation": (
                            "Inspect unusual observations. Consider "
                            "robust scaling or justified capping. "
                            "Do not remove valid observations automatically."
                        ),
                        "Priority": "Medium"
                    })

        return recommendations

    # 2. Feature recommendations
    def analyze_features(self):

        recommendations = []

        if (
            self.redundant_features is not None
            and not self.redundant_features.empty
        ):

            for _, row in self.redundant_features.iterrows():

                recommendations.append({
                    "Category": "Feature Redundancy",
                    "Issue": (
                        f"{row['Feature 1']} and "
                        f"{row['Feature 2']} are highly correlated"
                    ),
                    "Recommendation": (
                        "Evaluate whether both features are necessary. "
                        "Test feature removal using training-only "
                        "validation before making a decision."
                    ),
                    "Priority": "Medium"
                })

        return recommendations

    # 3. Model performance recommendations
    def analyze_model_performance(self):

        recommendations = []

        if (
            self.performance_report is None
            or self.performance_report.empty
        ):
            return recommendations

        for _, row in self.performance_report.iterrows():

            model = row["Model"]
            diagnosis = row["Diagnosis"]

            if diagnosis == "Overfitting":

                action = (
                    "Try regularization, tree pruning, reduced model "
                    "complexity or more representative training data."
                )

                priority = "High"

            elif diagnosis == "Possible Underfitting":

                action = (
                    "Try a more flexible algorithm, improved features "
                    "or reduced regularization."
                )

                priority = "High"

            elif diagnosis == "Moderate Performance":

                action = (
                    "Compare alternative algorithms and investigate "
                    "feature quality and model parameters."
                )

                priority = "Medium"

            elif diagnosis == "Good Generalization":

                action = (
                    "Performance looks promising on this split. "
                    "Validate using cross-validation and representative "
                    "unseen data before accepting the model."
                )

                priority = "Low"

            else:

                action = (
                    "Collect additional evaluation evidence before "
                    "making optimization decisions."
                )

                priority = "High"

            recommendations.append({
                "Category": "Model Performance",
                "Issue": f"{model}: {diagnosis}",
                "Recommendation": action,
                "Priority": priority
            })

        return recommendations

    # 4. Generate complete recommendation report
    def generate_recommendations(self):

        recommendations = []

        recommendations.extend(
            self.analyze_data_quality()
        )

        recommendations.extend(
            self.analyze_features()
        )

        recommendations.extend(
            self.analyze_model_performance()
        )

        if not recommendations:

            recommendations.append({
                "Category": "General",
                "Issue": "No major issues detected",
                "Recommendation": (
                    "Continue with model validation and "
                    "cross-validation."
                ),
                "Priority": "Low"
            })

        return recommendations