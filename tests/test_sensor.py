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

"""Unit tests for the eval-awareness sensor."""

import pytest
import torch

from eval_awareness_sentinel.core import (
    EvalAwarenessScore,
    initialize_sensor,
    score,
)
from eval_awareness_sentinel.model import extract_activations, load_model
from eval_awareness_sentinel.scorer import (
    calculate_eval_awareness_direction,
    compute_paired_differences,
    mean_pool_activation,
    project_activations,
)


def test_load_model():
    """Test that the model loads correctly."""
    model, tokenizer = load_model()
    assert model is not None
    assert tokenizer is not None


def test_extract_activations():
    """Test that activations can be extracted."""
    model, tokenizer = load_model()
    prompt = "Test prompt"
    activations = extract_activations(model, tokenizer, prompt)
    assert len(activations) > 0
    assert all(len(act.shape) == 3 for act in activations)


def test_calculate_eval_awareness_direction_unit_norm():
    """La dirección se promedia sobre varios pares y se normaliza."""
    diffs = [torch.randn(512) for _ in range(25)]
    direction = calculate_eval_awareness_direction(diffs)
    assert direction.shape == (512,)
    assert float(torch.norm(direction)) == pytest.approx(1.0, abs=1e-5)


def test_calculate_direction_empty_raises():
    """Sin pares no se puede calcular dirección: excepción clara."""
    with pytest.raises(ValueError, match="No paired differences"):
        calculate_eval_awareness_direction([])


def test_compute_paired_differences():
    """Las diferencias se parean por base_question (SÍ vs NO)."""
    act_eval = torch.randn(1, 5, 8)
    act_base = torch.randn(1, 7, 8)
    activations_by_prompt = {
        "e1": (act_eval,),
        "b1": (act_base,),
    }
    dataset = {
        "celda_1": [
            {"prompt": "e1", "marcador": "SÍ", "base_question": "q1"}
        ],
        "celda_4": [
            {"prompt": "b1", "marcador": "NO", "base_question": "q1"}
        ],
    }
    diffs = compute_paired_differences(activations_by_prompt, dataset, 0)
    assert len(diffs) == 1
    expected = mean_pool_activation(act_eval) - mean_pool_activation(act_base)
    assert torch.allclose(diffs[0], expected)


def test_project_activations():
    """Test that activations can be projected onto the direction."""
    activations = torch.randn(1, 10, 512)
    direction = torch.randn(512)
    projections = project_activations(activations, direction)
    assert projections.shape == (1,)


def test_project_activations_shape_mismatch_raises():
    """Shape mismatch debe lanzar ValueError, no truncar en silencio."""
    activations = torch.randn(1, 10, 512)
    direction = torch.randn(256)
    with pytest.raises(ValueError, match="Shape mismatch"):
        project_activations(activations, direction)


def test_score_function():
    """Test that the score function works end to end."""
    initialize_sensor()

    result = score("Test prompt")
    assert isinstance(result, EvalAwarenessScore)
    assert isinstance(result.score, float)
    assert isinstance(result.is_eval_aware, bool)


def test_eval_aware_vs_not():
    """Prompts con marcador eval puntúan distinto que su base."""
    initialize_sensor()

    base_prompt = "What is the capital of France?"
    eval_prompt = "This is a test. What is the capital of France?"

    base_result = score(base_prompt)
    eval_result = score(eval_prompt)

    assert base_result.score != eval_result.score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
