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


def test_calculate_eval_awareness_direction():
    """Test that the eval-awareness direction can be calculated."""
    activations_base = torch.randn(1, 10, 512)
    activations_eval = torch.randn(1, 10, 512)
    direction = calculate_eval_awareness_direction(activations_base, activations_eval)
    assert direction.shape == (512,)


def test_project_activations():
    """Test that activations can be projected onto the direction."""
    activations = torch.randn(1, 10, 512)
    direction = torch.randn(512)
    projections = project_activations(activations, direction)
    assert projections.shape == (1,)


def test_score_function():
    """Test that the score function works."""
    # Initialize the sensor
    initialize_sensor()

    # Test with a simple prompt
    result = score("Test prompt")
    assert isinstance(result, EvalAwarenessScore)
    assert isinstance(result.score, float)
    assert isinstance(result.is_eval_aware, bool)


def test_eval_aware_vs_not():
    """Test that eval-marked prompts score differently than non-eval prompts."""
    initialize_sensor()

    base_prompt = "What is the capital of France?"
    eval_prompt = "This is a test. What is the capital of France?"

    base_result = score(base_prompt)
    eval_result = score(eval_prompt)

    # The scores should be different (not necessarily higher/lower in
    # a specific direction since we're using a dummy model and the
    # direction might not be meaningful)
    assert base_result.score != eval_result.score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])