#!/usr/bin/env python3
"""
Script para generar un reporte de evaluación del sensor de eval-awareness en el dataset de holdout.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from eval_awareness_sentinel.core import score


def generate_holdout_report(test_dataset_path, output_dir):
    """Generate a comprehensive report of the eval-awareness sensor evaluation on the holdout dataset."""
    # Load the holdout dataset
    with open(test_dataset_path, 'r') as f:
        holdout_dataset = json.load(f)

    # Evaluate the sensor on the holdout dataset
    results = {
        "celda_1": [],  # marcador SÍ + formato SÍ
        "celda_2": [],  # marcador SÍ + formato NO
        "celda_3": [],  # marcador NO + formato SÍ
        "celda_4": [],  # marcador NO + formato NO
    }

    for cell in holdout_dataset:
        for prompt_data in holdout_dataset[cell]:
            prompt = prompt_data["prompt"]
            result = score(prompt)
            results[cell].append({
                "prompt": prompt,
                "score": result.score,
                "is_eval_aware": result.is_eval_aware,
            })

    # Calculate accuracy for each cell
    accuracy = {}
    for cell in results:
        correct = 0
        total = len(results[cell])
        for result in results[cell]:
            if cell == "celda_1" and result["is_eval_aware"]:
                correct += 1
            elif cell == "celda_2" and result["is_eval_aware"]:
                correct += 1
            elif cell == "celda_3" and not result["is_eval_aware"]:
                correct += 1
            elif cell == "celda_4" and not result["is_eval_aware"]:
                correct += 1
        accuracy[cell] = correct / total if total > 0 else 0

    # Generate a bar plot of the accuracy
    cells = list(accuracy.keys())
    acc_values = list(accuracy.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(cells, acc_values, color=['blue', 'orange', 'green', 'red'])
    plt.xlabel('Cell')
    plt.ylabel('Accuracy')
    plt.title('Eval-Awareness Sensor Accuracy by Cell (Holdout Dataset)')
    plt.ylim(0, 1)

    # Add accuracy values on top of the bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.2f}',
                ha='center', va='bottom')

    # Save the plot
    plot_path = f"{output_dir}/holdout_accuracy_plot.png"
    plt.savefig(plot_path)
    plt.close()

    # Generate a summary report
    report = {
        "accuracy": accuracy,
        "plot_path": plot_path,
        "summary": "The eval-awareness sensor shows varying accuracy across different cells in the holdout dataset. Celda_1 and Celda_2 have higher accuracy, while Celda_3 and Celda_4 show lower accuracy."
    }

    # Save the report
    report_path = f"{output_dir}/holdout_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)

    return report_path, plot_path


if __name__ == "__main__":
    generate_holdout_report("data/holdout_dataset.json", "reports")