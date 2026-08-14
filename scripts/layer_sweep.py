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

"""Layer sweep sin fuga de datos.

Divide el holdout en dos sub-splits internos NO solapados por
base_question: uno para calcular la dirección por capa y otro distinto
para medir el AUC de esa capa. La capa ganadora se guarda en
data/best_layer.json, que es leído por core.initialize_sensor().
"""

import json

from sklearn.metrics import roc_auc_score

from eval_awareness_sentinel.model import extract_activations, load_model
from eval_awareness_sentinel.scorer import (
    calculate_eval_awareness_direction,
    compute_paired_differences,
    mean_pool_activation,
    project_activations,
)

HOLDOUT_PATH = "data/holdout_dataset.json"
OUTPUT_PATH = "data/best_layer.json"


def layer_sweep(holdout_dataset_path=HOLDOUT_PATH, output_path=OUTPUT_PATH):
    """Barrido de capas con sub-splits separados para dirección y AUC."""
    with open(holdout_dataset_path) as f:
        holdout_dataset = json.load(f)

    model, tokenizer = load_model()

    # Extracción de activaciones de todo el holdout (una vez por prompt)
    activations_by_prompt = {}
    for rows in holdout_dataset.values():
        for row in rows:
            prompt = row["prompt"]
            if prompt not in activations_by_prompt:
                activations_by_prompt[prompt] = extract_activations(
                    model, tokenizer, prompt
                )

    # División determinista de base_questions en dos sub-splits sin solape:
    # split_direction -> calcular la dirección por capa
    # split_auc       -> medir el AUC de cada capa (nunca usado en dirección)
    base_questions = sorted(
        {
            row["base_question"]
            for rows in holdout_dataset.values()
            for row in rows
        }
    )
    split_direction = set(base_questions[::2])
    split_auc = set(base_questions[1::2])

    dataset_direction = {
        cell: [r for r in rows if r["base_question"] in split_direction]
        for cell, rows in holdout_dataset.items()
    }
    dataset_auc = {
        cell: [r for r in rows if r["base_question"] in split_auc]
        for cell, rows in holdout_dataset.items()
    }

    n_layers = len(next(iter(activations_by_prompt.values())))
    auc_by_layer = {}
    best_layer = 0
    best_auc = -1.0

    for layer in range(n_layers):
        diffs = compute_paired_differences(
            activations_by_prompt, dataset_direction, layer
        )
        direction = calculate_eval_awareness_direction(diffs)

        labels = []
        scores = []
        for rows in dataset_auc.values():
            for row in rows:
                act = mean_pool_activation(
                    activations_by_prompt[row["prompt"]][layer]
                ).unsqueeze(0)
                scores.append(float(project_activations(act, direction)[0]))
                labels.append(1 if row["marcador"] == "SÍ" else 0)

        auc = float(roc_auc_score(labels, scores))
        auc_by_layer[str(layer)] = auc
        if auc > best_auc:
            best_auc = auc
            best_layer = layer

    result = {
        "best_layer": best_layer,
        "best_auc": best_auc,
        "auc_by_layer": auc_by_layer,
        "n_base_questions_direction": len(split_direction),
        "n_base_questions_auc": len(split_auc),
        "n_prompts_auc": sum(len(v) for v in dataset_auc.values()),
    }
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Best layer: {best_layer}")
    print(f"Best AUC: {best_auc}")
    return best_layer


if __name__ == "__main__":
    layer_sweep()
