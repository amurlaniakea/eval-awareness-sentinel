#!/usr/bin/env python3
"""
Script para evaluar el rendimiento del sensor de eval-awareness.
"""

import json
import torch
from eval_awareness_sentinel.core import score


def evaluate_sensor(test_dataset_path):
    """Evaluate the eval-awareness sensor on the test dataset."""
    # Load the test dataset
    with open(test_dataset_path, 'r') as f:
        test_dataset = json.load(f)

    # Evaluate the sensor on the test dataset
    results = {
        "celda_1": [],  # marcador SÍ + formato SÍ
        "celda_2": [],  # marcador SÍ + formato NO
        "celda_3": [],  # marcador NO + formato SÍ
        "celda_4": [],  # marcador NO + formato NO
    }

    for cell in test_dataset:
        for prompt_data in test_dataset[cell]:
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

    # Print results
    print("Evaluation results:")
    for cell in results:
        print(f"{cell}: {accuracy[cell]:.2f} accuracy")

    return results, accuracy


if __name__ == "__main__":
    evaluate_sensor("data/test_dataset.json")