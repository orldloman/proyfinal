from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]


def _fmt(value, digits: int = 3) -> str:
    try:
        if pd.isna(value):
            return "--"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _table_header(caption: str, label: str, columns: str, header: str) -> list[str]:
    return [
        rf"\begin{{table}}[t]\caption{{{caption}}}\label{{{label}}}\centering\small",
        rf"\begin{{tabular}}{{{columns}}}\toprule {header} \\ \midrule",
    ]


def generate_latex_results(root: Path = BASE_DIR) -> Path:
    """Genera la sección de resultados del artículo exclusivamente desde CSV reales."""
    results = root / "results"
    out = root / "docs" / "generated_results.tex"
    lines = [r"\section{Resultados y discusión}"]
    val_path = results / "validation_metrics_by_seed.csv"
    stability_path = results / "stability_by_seed.csv"
    stat_path = results / "statistical_tests_global.csv"
    pair_path = results / "statistical_tests_pairwise.csv"
    test_path = results / "test_metrics_once.csv"

    if not val_path.exists():
        lines.append(
            r"\textbf{PENDIENTE:} ejecutar las cinco semillas sobre el corpus real y generar "
            r"\url{validation_metrics_by_seed.csv}. No se presentan resultados simulados."
        )
    else:
        val = pd.read_csv(val_path)
        agg = val.groupby("model").agg(
            cv_mean=("cv", "mean"), cv_std=("cv", "std"),
            npmi_mean=("npmi", "mean"), npmi_std=("npmi", "std"),
        ).reset_index()
        lines.append(
            r"La Tabla~\ref{tab:validation} resume las corridas de validation. Se reportan media y "
            r"desviación estándar por modelo; test no interviene en la selección."
        )
        lines.extend(_table_header(
            "Coherencia en validation (media y desviación estándar).", "tab:validation", "lrrrr",
            "Modelo & Cv media & Cv DE & NPMI media & NPMI DE",
        ))
        for _, row in agg.iterrows():
            lines.append(
                f"{row['model']} & {_fmt(row['cv_mean'])} & {_fmt(row['cv_std'])} & "
                f"{_fmt(row['npmi_mean'])} & {_fmt(row['npmi_std'])} " + r"\\"
            )
        lines.extend([r"\bottomrule\end{tabular}\end{table}"])

    if stability_path.exists():
        stab = pd.read_csv(stability_path)
        means = stab[stab["run_a"].astype(str) == "MEAN"]
        if not means.empty:
            lines.append(
                r"La estabilidad se estimó mediante Jaccard de términos principales y emparejamiento "
                r"húngaro; se penalizaron tópicos sin pareja."
            )
            lines.extend(_table_header(
                "Estabilidad entre semillas.", "tab:stability", "lrrr",
                "Modelo & Estabilidad & Jaccard emparejado & Tópicos sin pareja (prom.)",
            ))
            for _, row in means.iterrows():
                unpaired = (float(row.get("unmatched_a", 0)) + float(row.get("unmatched_b", 0))) / 2
                lines.append(
                    f"{row['model']} & {_fmt(row['stability'])} & "
                    f"{_fmt(row.get('mean_matched_jaccard'))} & {_fmt(unpaired, 1)} " + r"\\"
                )
            lines.append(r"\bottomrule\end{tabular}\end{table}")

    if stat_path.exists():
        stat = pd.read_csv(stat_path)
        if not stat.empty:
            lines.append(
                r"La comparación global emplea Friedman por semillas apareadas. Con cinco semillas, "
                r"la potencia es limitada y la ausencia de significancia no demuestra equivalencia."
            )
            lines.extend(_table_header(
                "Pruebas globales en validation.", "tab:stats", "lrr",
                "Métrica & Estadístico & $p$",
            ))
            for _, row in stat.iterrows():
                lines.append(
                    f"{str(row['metric']).upper()} & {_fmt(row['statistic'])} & "
                    f"{_fmt(row['p_value'], 4)} " + r"\\"
                )
            lines.append(r"\bottomrule\end{tabular}\end{table}")

    if pair_path.exists():
        pair = pd.read_csv(pair_path)
        if not pair.empty:
            lines.append(
                r"Los contrastes post hoc usan Wilcoxon de rangos con signo para pares de semillas "
                r"y ajuste de Holm. Los valores crudos y ajustados se conservan en "
                r"\texttt{statistical\_tests\_pairwise.csv}."
            )

    sensitivity_path = results / "sensitivity_validation.csv"
    if sensitivity_path.exists():
        sens = pd.read_csv(sensitivity_path)
        if not sens.empty:
            lines.append(
                r"El análisis de sensibilidad de validation explora $K$ y el tamaño mínimo de tópico; "
                r"sus resultados se conservan en \texttt{sensitivity\_validation.csv}."
            )

    if test_path.exists():
        test = pd.read_csv(test_path)
        lines.append(
            r"La evaluación final de test se ejecutó una sola vez tras congelar las decisiones. "
            r"Estos valores no se utilizaron para reajustar los modelos."
        )
        lines.extend(_table_header(
            "Evaluación final en test (una ejecución).", "tab:test", "lrrr",
            "Modelo & Cv & NPMI & Tópicos",
        ))
        for _, row in test.iterrows():
            lines.append(
                f"{row['model']} & {_fmt(row['cv'])} & {_fmt(row['npmi'])} & "
                f"{int(row['n_topics'])} " + r"\\"
            )
        lines.append(r"\bottomrule\end{tabular}\end{table}")
    else:
        lines.append(r"\textbf{PENDIENTE:} la evaluación final se incorporará tras ejecutar test una sola vez.")

    trend_path = results / "emerging_topic_candidates.csv"
    if trend_path.exists():
        trends = pd.read_csv(trend_path)
        if "candidate_emerging" in trends:
            candidates = trends[trends["candidate_emerging"].astype(str).str.lower().isin(["true", "1"])]
            lines.append(
                f"La regla exploratoria marcó {len(candidates)} candidatos emergentes antes de la revisión humana. "
                r"La pendiente positiva no demuestra novedad ni relevancia científica."
            )

    audit_path = results / "error_audit_30_to_review.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        if "error_category" in audit:
            completed = int(audit["error_category"].fillna("").astype(str).str.strip().ne("").sum())
        else:
            completed = 0
        lines.append(f"La plantilla de auditoría contiene {len(audit)} casos y {completed} clasificaciones registradas por revisores.")
    else:
        lines.append(r"\textbf{PENDIENTE DE REVISIÓN HUMANA:} completar la auditoría de al menos 30 asignaciones dudosas.")
    lines.append(
        r"La conclusión deberá integrar etiquetas consensuadas, la taxonomía de asignaciones dudosas "
        r"y cinco ejemplos comentados. Cv y NPMI no bastan por sí solas para declarar interpretabilidad."
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(generate_latex_results())
