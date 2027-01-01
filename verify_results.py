"""Recompute accuracy and macro-F1 from public aggregate tables, offline."""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

OUTPUTS = Path(__file__).resolve().parent / "outputs"
TABLES = OUTPUTS / "tables"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, target, label):
    if not isclose(actual, float(target), abs_tol=1e-9):
        raise ValueError(f"{label} mismatch: computed {actual}, saved {target}")


def main():
    manifest = json.loads((OUTPUTS / "run_manifest.json").read_text(encoding="utf-8"))
    summary = rows(TABLES / "all_experiments_comparison.csv")
    lookup = {(row["experiment_name"], row["task"]): row for row in summary}
    tasks = {"age": 9, "gender": 2, "race": 7}
    experiments = manifest["experiments"]
    if len(experiments) != 4 or len(summary) != 12 or len(lookup) != 12:
        raise ValueError("Expected four experiments with three distinct tasks each.")

    print(f"{'Experiment':32} {'Task':8} {'Accuracy':>9} {'Macro-F1':>9}")
    for run in experiments.values():
        name = run["config"]["experiment_name"]
        classes = rows(TABLES / f"{name}_per_class_metrics.csv")
        for task, count in tasks.items():
            label = f"{name}/{task}"
            subset = [row for row in classes if row["task"] == task]
            if len(subset) != count or len({row["class_name"] for row in subset}) != count:
                raise ValueError(f"Incorrect class count for {label}")
            size = sum(float(row["support"]) for row in subset)
            check(size, manifest["test_size"], f"{label} test size")
            # Recall times class support gives the number of correct predictions.
            hits = sum(float(row["recall"]) * float(row["support"]) for row in subset)
            accuracy = hits / size
            macro_f1 = mean(float(row["f1_score"]) for row in subset)
            saved = lookup[name, task]
            check(accuracy, saved["accuracy"], f"{label} accuracy")
            check(macro_f1, saved["macro_f1"], f"{label} macro-F1")
            print(f"{name:32} {task:8} {accuracy:9.2%} {macro_f1:9.2%}")


if __name__ == "__main__":
    main()
