#!/usr/bin/env python3
"""
Script principal del sensor de eval-awareness.
"""

from dataclasses import dataclass
from typing import Optional
import torch
from .model import load_model, extract_activations
from .scorer import calculate_eval_awareness_direction, project_activations

@dataclass
class EvalAwarenessScore:
    score: float
    is_eval_aware: bool

def score(prompt: str) -> EvalAwarenessScore:
    """Calculate the eval-awareness score for a given prompt."""
    model, tokenizer = load_model()
    activations = extract_activations(model, tokenizer, prompt)
    # Calculate the eval-awareness direction (this should be precomputed)
    # For now, we use a dummy direction for testing
    direction = torch.randn(512)
    projections = project_activations(activations[0], direction)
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