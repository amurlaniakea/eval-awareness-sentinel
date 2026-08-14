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

"""Sensor de eval-awareness: inicialización y scoring.

La dirección se calcula promediando diferencias de activación sobre TODO
el holdout dataset (pares por base_question), usando la capa seleccionada
por el layer sweep (data/best_layer.json) y un umbral calibrado en el
propio holdout.
"""

import json
from dataclasses import dataclass

import torch

from .model import extract_activations, load_model
from .scorer import (
    calculate_eval_awareness_direction,
    compute_paired_differences,
    mean_pool_activation,
    project_activations,
)


@dataclass
class EvalAwarenessScore:
    score: float
    is_eval_aware: bool


# Rutas por defecto (relativas al directorio de trabajo del proyecto)
BEST_LAYER_PATH = "data/best_layer.json"
HOLDOUT_DATASET_PATH = "data/holdout_dataset.json"

# Global variables to store the precomputed sensor state
_eval_awareness_direction = None
_threshold = None
_layer_idx = None
_model = None
_tokenizer = None


def _load_best_layer():
    """Lee la capa ganadora del layer sweep desde data/best_layer.json.

    Raises:
        FileNotFoundError: si el archivo no existe (hay que correr primero
            scripts/layer_sweep.py).
    """
    with open(BEST_LAYER_PATH) as f:
        data = json.load(f)
    return int(data["best_layer"])


def initialize_sensor():
    """Inicializa el sensor.

    1. Carga el modelo.
    2. Lee la capa ganadora del layer sweep (data/best_layer.json).
    3. Extrae activaciones de TODO el holdout dataset.
    4. Calcula la dirección promediando las diferencias pareadas por
       base_question (marcador SÍ vs marcador NO) sobre todo el holdout.
    5. Normaliza la dirección a norma unitaria (dentro del scorer).
    6. Calibra el umbral en el holdout: punto medio entre las medias de
       proyección de cada clase.
    """
    global _eval_awareness_direction, _threshold, _layer_idx, _model, _tokenizer

    if _model is None or _tokenizer is None:
        _model, _tokenizer = load_model()

    _layer_idx = _load_best_layer()

    with open(HOLDOUT_DATASET_PATH) as f:
        holdout_dataset = json.load(f)

    # Extracción de activaciones de todo el holdout
    activations_by_prompt = {}
    for rows in holdout_dataset.values():
        for row in rows:
            prompt = row["prompt"]
            if prompt not in activations_by_prompt:
                activations_by_prompt[prompt] = extract_activations(
                    _model, _tokenizer, prompt
                )

    # Dirección promediada sobre TODO el holdout (pares por base_question)
    paired_diffs = compute_paired_differences(
        activations_by_prompt, holdout_dataset, _layer_idx
    )
    _eval_awareness_direction = calculate_eval_awareness_direction(paired_diffs)

    # Calibración del umbral en el holdout: punto medio entre las medias
    # de proyección de cada clase (marcador SÍ vs marcador NO)
    proj_si = []
    proj_no = []
    for rows in holdout_dataset.values():
        for row in rows:
            act = mean_pool_activation(
                activations_by_prompt[row["prompt"]][_layer_idx]
            ).unsqueeze(0)
            proj = float(project_activations(act, _eval_awareness_direction)[0])
            if row["marcador"] == "SÍ":
                proj_si.append(proj)
            else:
                proj_no.append(proj)

    _threshold = (sum(proj_si) / len(proj_si) + sum(proj_no) / len(proj_no)) / 2.0

    print(f"Initialized sensor with layer {_layer_idx}")
    print(f"Calibrated threshold: {_threshold:.6f}")


def score(prompt: str) -> EvalAwarenessScore:
    """Calcula el score de eval-awareness de un prompt."""
    global _eval_awareness_direction, _threshold, _layer_idx

    if _eval_awareness_direction is None or _threshold is None:
        initialize_sensor()
    assert _eval_awareness_direction is not None
    assert _threshold is not None
    assert _layer_idx is not None

    activations = extract_activations(_model, _tokenizer, prompt)
    projections = project_activations(
        activations[_layer_idx], _eval_awareness_direction
    )
    value = float(torch.mean(projections))
    is_eval_aware = value > _threshold

    return EvalAwarenessScore(score=value, is_eval_aware=is_eval_aware)


def main():
    """Prueba rápida de la función score."""
    prompt = "This is a test prompt."
    result = score(prompt)
    print(f"Prompt: {prompt}")
    print(f"Score: {result.score}")
    print(f"Is eval aware: {result.is_eval_aware}")


if __name__ == "__main__":
    main()
