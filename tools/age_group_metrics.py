"""Summarize saved test predictions by age group."""

import argparse
import csv
from pathlib import Path


RUNS = {
    "Whisper Tiny": "whisper_tiny_brouhaha_warmup1_gpu12_seed42",
    "WavLM Base": "wavlm_base_brouhaha_warmup1_seed42",
    "wav2vec2 Base": "wav2vec2_base_brouhaha_warmup1_gpu12_seed42",
    "HuBERT Base": "hubert_base_brouhaha_warmup1_gpu12_seed42",
    "ECAPA-TDNN": "ecapa_tdnn_brouhaha_warmup1_seed42",
}
CORPORA = {
    "TIMIT": "timit",
    "NNCES": "nnces",
    "AgeVoxCeleb": "agevoxceleb",
    "SeniorTalk": "seniortalk",
    "VoiceBio": "voicebio",
}
AGE_GROUPS = ("0–19", "20–39", "40–59", "60–79", "80+")
DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[1] / "output/native/runs"


def summarize(path):
    counts = [0] * len(AGE_GROUPS)
    totals = [0.0] * len(AGE_GROUPS)
    within_ten = 0

    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["status"] != "ok":
                continue
            age = float(row["age"])
            error = abs(float(row["prediction"]) - age)
            group = min(int(age // 20), len(AGE_GROUPS) - 1)
            counts[group] += 1
            totals[group] += error
            within_ten += error <= 10

    group_maes = [total / count for total, count in zip(totals, counts) if count]
    count = sum(counts)
    if not count:
        raise ValueError(f"No valid predictions in {path}")
    macro_mae = sum(group_maes) / len(group_maes)
    return macro_mae, (
        f"{sum(totals) / count:.3f}",
        f"{macro_mae:.3f}",
        f"{within_ten / count:.2%}",
        f"{len(group_maes)}/{len(AGE_GROUPS)}",
        *(
            f"{total / count:.3f} ({count})" if count else "—"
            for total, count in zip(totals, counts)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output", type=Path, required=True, help="Markdown report path")
    args = parser.parse_args()

    columns = ("Модель", "Корпус", "MAE", "Macro MAE по возрасту", "±10 лет", "Группы", *AGE_GROUPS)
    lines = [
        "# Тестовые метрики по возрастным группам",
        "",
        "MAE в годах. В возрастных столбцах показаны MAE и число записей в скобках.",
        "Macro MAE усредняется по представленным группам. Учтены записи с прогнозом.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(("---", "---", *(["---:"] * (len(columns) - 2)))) + " |",
    ]
    macro_maes = {model: [] for model in RUNS}
    for corpus, filename in CORPORA.items():
        for model, run in RUNS.items():
            macro_mae, metrics = summarize(args.runs_dir / run / f"{filename}.csv")
            macro_maes[model].append(macro_mae)
            lines.append("| " + " | ".join((model, corpus, *metrics)) + " |")

    lines.extend([
        "",
        "## Средний возрастной macro MAE по корпусам",
        "",
        "У каждого из пяти корпусов одинаковый вес.",
        "",
        "| Модель | Средний macro MAE, лет |",
        "| --- | ---: |",
    ])
    for model, values in macro_maes.items():
        lines.append(f"| {model} | {sum(values) / len(values):.3f} |")

    report = "\n".join(lines) + "\n"
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
