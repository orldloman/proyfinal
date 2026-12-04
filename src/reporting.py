from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path else BASE_DIR / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_figures(root: Path = BASE_DIR) -> dict[str, str]:
    results = root / "results"
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}

    manifest_path = root / "data" / "processed" / "data_manifest.json"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        year_counts = manifest.get("year_distribution_main", {})
        if year_counts:
            years = sorted(map(int, year_counts))
            values = [year_counts[str(y)] if str(y) in year_counts else year_counts[y] for y in years]
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(years, values)
            ax.set_title("Documentos incluidos por año")
            ax.set_xlabel("Año de publicación")
            ax.set_ylabel("Número de documentos")
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            path = figures / "corpus_by_year.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            generated["corpus_by_year"] = str(path.relative_to(root))

    val_path = results / "validation_metrics_by_seed.csv"
    if val_path.exists():
        frame = pd.read_csv(val_path)
        for metric in ["cv", "npmi"]:
            agg = frame.groupby("model")[metric].agg(["mean", "std"]).reset_index()
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(agg["model"], agg["mean"], yerr=agg["std"].fillna(0), capsize=4)
            ax.set_title(f"Coherencia {metric.upper()} en validación (media ± DE)")
            ax.set_xlabel("Modelo")
            ax.set_ylabel(metric.upper())
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            path = figures / f"validation_{metric}.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            generated[f"validation_{metric}"] = str(path.relative_to(root))

    stability_path = results / "stability_by_seed.csv"
    if stability_path.exists():
        stability = pd.read_csv(stability_path)
        stability = stability[stability["run_a"] == "MEAN"].copy()
        if not stability.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(stability["model"], stability["stability"])
            ax.set_title("Estabilidad entre semillas (Jaccard + emparejamiento húngaro)")
            ax.set_xlabel("Modelo")
            ax.set_ylabel("Estabilidad media")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            path = figures / "stability_by_model.png"
            fig.savefig(path, dpi=220)
            plt.close(fig)
            generated["stability_by_model"] = str(path.relative_to(root))

    for model_name in ["lda", "nmf", "bertopic"]:
        freq_path = results / f"temporal_frequency_{model_name}.csv"
        if freq_path.exists():
            freq = pd.read_csv(freq_path)
            if not freq.empty:
                pivot = freq.pivot_table(index="year", columns="topic", values="relative_frequency", fill_value=0)
                fig, ax = plt.subplots(figsize=(9, 5))
                for topic in pivot.columns:
                    ax.plot(pivot.index, pivot[topic], marker="o", linewidth=1.2, label=f"T{topic}")
                ax.set_title(f"Frecuencia relativa por año - {model_name.upper()}")
                ax.set_xlabel("Año")
                ax.set_ylabel("Proporción dentro del año")
                ax.grid(alpha=0.25)
                if len(pivot.columns) <= 12:
                    ax.legend(title="Tópico", ncol=2, fontsize=8)
                fig.tight_layout()
                path = figures / f"temporal_{model_name}.png"
                fig.savefig(path, dpi=220)
                plt.close(fig)
                generated[f"temporal_{model_name}"] = str(path.relative_to(root))

    with (results / "figure_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(generated, f, ensure_ascii=False, indent=2)
    return generated


if __name__ == "__main__":
    print(json.dumps(make_figures(), ensure_ascii=False, indent=2))
