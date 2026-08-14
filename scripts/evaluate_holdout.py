#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Pedro Sordo Martínez <amurlaniakea@gmail.com>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Copyright (C) 2026 Pedro Sordo Martínez <amurlaniakea@gmail.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public
# License along with this program.  If not, see
# <https://www.gnu.org/licenses/>.

"""
Script para evaluar el rendimiento del sensor de eval-awareness en el dataset de holdout.
"""

import json
import torch
from eval_awareness_sentinel.core import score


def evaluate_holdout(test_dataset_path):
    """Evaluate the eval-awareness sensor on the holdout dataset."""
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

    # Print results
    print("Holdout evaluation results:")
    for cell in results:
        print(f"{cell}: {accuracy[cell]:.2f} accuracy")

    return results, accuracy


if __name__ == "__main__":
    evaluate_holdout("data/holdout_dataset.json")