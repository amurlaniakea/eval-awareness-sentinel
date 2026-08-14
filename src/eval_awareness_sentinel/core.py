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
Script principal del sensor de eval-awareness.
"""

from dataclasses import dataclass

import torch

from .model import extract_activations, load_model
from .scorer import calculate_eval_awareness_direction, project_activations


@dataclass
class EvalAwarenessScore:
    score: float
    is_eval_aware: bool

# Global variables to store the precomputed direction
_eval_awareness_direction = None
_model = None
_tokenizer = None

def initialize_sensor():
    """Initialize sensor: load model and compute eval-awareness direction."""
    global _eval_awareness_direction, _model, _tokenizer
    if _model is None or _tokenizer is None:
        _model, _tokenizer = load_model()

    # Load the holdout dataset to compute the direction
    import json
    with open("data/holdout_dataset.json", 'r') as f:
        holdout_dataset = json.load(f)

    # Extract activations for a few prompts to compute the direction
    # We'll use the first prompt from celda_1 (eval) and celda_4 (base)
    eval_prompt = holdout_dataset["celda_1"][0]["prompt"]
    base_prompt = holdout_dataset["celda_4"][0]["prompt"]

    eval_activations = extract_activations(_model, _tokenizer, eval_prompt)
    base_activations = extract_activations(_model, _tokenizer, base_prompt)

    # Use the best layer (layer 0 for now, should be configurable)
    layer_idx = 0
    _eval_awareness_direction = calculate_eval_awareness_direction(
        base_activations[layer_idx],
        eval_activations[layer_idx]
    )

    print(f"Initialized sensor with layer {layer_idx}")

def score(prompt: str) -> EvalAwarenessScore:
    """Calculate the eval-awareness score for a given prompt."""
    global _eval_awareness_direction, _model, _tokenizer

    if _eval_awareness_direction is None:
        initialize_sensor()

    activations = extract_activations(_model, _tokenizer, prompt)

    # Use the same layer as used for direction computation
    layer_idx = 0
    projections = project_activations(activations[layer_idx], _eval_awareness_direction)
    score = float(torch.mean(projections))
    is_eval_aware = score > 0.5

    return EvalAwarenessScore(score=score, is_eval_aware=is_eval_aware)

def main():
    """Test the score function."""
    prompt = "This is a test prompt."
    result = score(prompt)
    print(f"Prompt: {prompt}")
    print(f"Score: {result.score}")
    print(f"Is eval aware: {result.is_eval_aware}")

if __name__ == "__main__":
    main()
