
from pathlib import Path
import pandas as pd

REPORT_DIR = Path("reports/explainability")
OUTPUT_FILE = REPORT_DIR / "unified_xai_evaluation_report.md"

def load_csv(filename):
    path = REPORT_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    print(f"WARNING: Missing {filename}")
    return None

def mean_value(df, column):
    if df is not None and column in df.columns:
        return float(df[column].mean())
    return None

def fmt(value):
    return f"{value:.4f}" if value is not None else "N/A"

def section(title):
    return f"\n## {title}\n"

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    faith = load_csv("faithfulness_evaluation.csv")
    stability = load_csv("stability_evaluation.csv")
    lime = load_csv("lime_stability_evaluation.csv")
    shap_ig = load_csv("shap_ig_band_comparison.csv")
    ablation = load_csv("spectral_ablation_summary.csv")
    shap = load_csv("shap_validation_band_importance.csv")

    lines = [
        "# GeoConcept-XAI: Unified Explainability Evaluation Report",
        "",
        "## 1. Overview",
        "",
        "This report consolidates preliminary explainability experiments "
        "for the trained GeoConceptNet model on EuroSAT Multispectral data.",
        "",
        "The evaluated methods include Integrated Gradients (IG), LIME, SHAP, "
        "deletion/insertion faithfulness, attribution stability, and spectral "
        "band ablation.",
        "",
    ]

    # Faithfulness
    lines += [section("2. IG Faithfulness Evaluation")]

    if faith is not None:
        n = len(faith)
        classes = faith["true_class_name"].nunique() if "true_class_name" in faith.columns else "N/A"
        accuracy = faith["prediction_correct"].mean() if "prediction_correct" in faith.columns else None

        lines += [
            f"- Images evaluated: {n}",
            f"- Classes represented: {classes}",
            f"- Initial prediction accuracy: {fmt(accuracy)}",
            f"- Mean IG deletion AUC: {fmt(mean_value(faith, 'ig_deletion_auc'))}",
            f"- Mean random deletion AUC: {fmt(mean_value(faith, 'random_deletion_auc'))}",
            f"- Mean IG deletion advantage: {fmt(mean_value(faith, 'ig_deletion_advantage'))}",
            f"- Mean IG insertion AUC: {fmt(mean_value(faith, 'ig_insertion_auc'))}",
            f"- Mean random insertion AUC: {fmt(mean_value(faith, 'random_insertion_auc'))}",
            f"- Mean IG insertion advantage: {fmt(mean_value(faith, 'ig_insertion_advantage'))}",
            "",
            "Interpretation: Compare IG-guided perturbation curves with random "
            "baselines. Results provide evidence about attribution faithfulness "
            "under the chosen masking and scoring procedure, not a universal proof.",
            "",
        ]

    # IG stability
    lines += [section("3. Integrated Gradients Stability")]

    if stability is not None:
        consistency = stability["prediction_consistent"].mean() if "prediction_consistent" in stability.columns else None
        noise = stability["noise_std"].unique().tolist() if "noise_std" in stability.columns else []

        lines += [
            f"- Images evaluated: {len(stability)}",
            f"- Mean attribution cosine similarity: {fmt(mean_value(stability, 'cosine_similarity'))}",
            f"- Mean attribution difference: {fmt(mean_value(stability, 'attribution_difference'))}",
            f"- Prediction consistency: {fmt(consistency)}",
            f"- Noise levels used: {noise}",
            "",
            "Interpretation: High attribution similarity and prediction consistency "
            "indicate stability under the evaluated perturbation setting. "
            "Additional noise levels and a broader sample are needed for stronger conclusions.",
            "",
        ]

    # LIME
    lines += [section("4. LIME Explanation Stability")]

    if lime is not None:
        consistency = lime["prediction_consistent"].mean() if "prediction_consistent" in lime.columns else None

        lines += [
            f"- Images evaluated: {len(lime)}",
            f"- Mean explanation cosine similarity: {fmt(mean_value(lime, 'mean_cosine_similarity'))}",
            f"- Mean explanation Spearman correlation: {fmt(mean_value(lime, 'mean_spearman_correlation'))}",
            f"- Prediction consistency: {fmt(consistency)}",
            f"- LIME samples per explanation: {lime['lime_samples'].unique().tolist() if 'lime_samples' in lime.columns else 'N/A'}",
            f"- Repeated runs: {lime['lime_runs'].unique().tolist() if 'lime_runs' in lime.columns else 'N/A'}",
            "",
            "Interpretation: Similarity scores summarize the repeatability of "
            "the tested local explanations. LIME remains sensitive to segmentation, "
            "perturbation design, and sampling choices.",
            "",
        ]

    # SHAP versus IG
    lines += [section("5. SHAP and IG Spectral Attribution Comparison")]

    if shap_ig is not None:
        shap_col = "Mean_SHAP_Importance"
        ig_col = "Mean_IG_Importance"

        if shap_col in shap_ig.columns and ig_col in shap_ig.columns:
            corr = shap_ig[shap_col].corr(shap_ig[ig_col], method="spearman")
            shap_top = shap_ig.sort_values(shap_col, ascending=False).iloc[0]["Band"]
            ig_top = shap_ig.sort_values(ig_col, ascending=False).iloc[0]["Band"]

            lines += [
                f"- Bands compared: {len(shap_ig)}",
                f"- Spearman rank correlation: {fmt(corr)}",
                f"- Highest mean SHAP band: {shap_top}",
                f"- Highest mean IG band: {ig_top}",
                "",
                "Interpretation: Rank correlation indicates agreement between "
                "the two attribution methods in this experiment. It does not "
                "establish that either method is intrinsically correct.",
                "",
            ]

    # SHAP
    lines += [section("6. SHAP Band Importance")]

    if shap is not None:
        top = shap.sort_values("Mean_SHAP_Importance", ascending=False).head(5)

        lines += [
            f"- Bands summarized: {len(shap)}",
            "- Top 5 bands by mean SHAP importance:",
            "",
        ]

        for _, row in top.iterrows():
            lines.append(
                f"  - {row['Band']}: importance {row['Mean_SHAP_Importance']:.6f}, "
                f"standard deviation {row['Std_SHAP_Importance']:.6f}"
            )

        lines += [
            "",
            "Interpretation: These values describe attribution magnitude "
            "for the evaluated sample and class distribution. They should not "
            "be interpreted as universal physical importance of Sentinel-2 bands.",
            "",
        ]

    # Band ablation
    lines += [section("7. Spectral Band Ablation")]

    if ablation is not None:
        top = ablation.sort_values("mean_accuracy_drop", ascending=False).head(5)

        lines += [
            f"- Bands evaluated: {len(ablation)}",
            "- Top 5 bands by mean accuracy drop after ablation:",
            "",
        ]

        for _, row in top.iterrows():
            lines.append(
                f"  - {row['band']}: accuracy drop "
                f"{row['mean_accuracy_drop']:.4f}, "
                f"ablated accuracy {row['mean_ablated_accuracy']:.4f}"
            )

        lines += [
            "",
            "Interpretation: Ablation measures model dependence on each input "
            "band under the chosen zero-normalized-value replacement. It does "
            "not directly measure intrinsic environmental or physical relevance.",
            "",
        ]

    # Limitations
    lines += [
        section("8. Experimental Limitations"),
        "- Results are preliminary and depend on the evaluated sample subsets.",
        "- Some explanation experiments use small samples and may be concentrated "
        "in particular classes.",
        "- The class-balanced faithfulness experiment evaluates 3 images per class.",
        "- Explanation stability was tested under selected noise conditions only.",
        "- Attribution methods can be sensitive to baseline, perturbation, "
        "segmentation, and sampling choices.",
        "- Attention visualizations are not automatically faithful explanations.",
        "- The validation split was used for method development and evaluation; "
        "the held-out test split should remain reserved for final evaluation.",
        "",
        section("9. Overall Conclusion"),
        "The explainability pipeline provides multiple complementary views of "
        "GeoConceptNet predictions, including spatial attribution, spectral "
        "importance, local explanations, perturbation stability, and quantitative "
        "faithfulness evaluation. Initial results show promising evidence that "
        "some explanation methods identify influential input regions and bands. "
        "Further class-balanced, multi-condition validation is required before "
        "making broad claims about explanation reliability.",
        "",
        "## 10. Source Result Files",
        "",
        "- faithfulness_evaluation.csv",
        "- stability_evaluation.csv",
        "- lime_stability_evaluation.csv",
        "- shap_ig_band_comparison.csv",
        "- spectral_ablation_summary.csv",
        "- spectral_ablation_validation.csv",
        "- shap_validation_band_importance.csv",
        "",
    ]

    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\nUnified XAI report generated successfully.")
    print(f"Saved to: {OUTPUT_FILE.resolve()}")

if __name__ == "__main__":
    main()
