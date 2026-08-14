#!/usr/bin/env python3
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
