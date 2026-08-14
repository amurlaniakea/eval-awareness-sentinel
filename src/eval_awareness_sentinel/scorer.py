#!/usr/bin/env python3
"""
Script para calcular scores de eval-awareness.
"""

import torch


def calculate_eval_awareness_direction(activations_base, activations_eval):
    """Calculate the eval-awareness direction from activation differences."""
    # Use mean pooling for sequence dimension
    if len(activations_base.shape) == 3:
        activations_base = activations_base.mean(dim=1)
    if len(activations_eval.shape) == 3:
        activations_eval = activations_eval.mean(dim=1)

    # Calculate the difference between eval and base activations
    diff = activations_eval - activations_base
    # Aggregate the differences to get the direction
    direction = torch.mean(diff, dim=0)
    return direction

def project_activations(activations, direction):
    """Project activations onto the eval-awareness direction."""
    # Use mean pooling for sequence dimension
    if len(activations.shape) == 3:
        activations_flat = activations.mean(dim=1)  # (batch, hidden_dim)
    else:
        activations_flat = activations.view(activations.shape[0], -1)

    direction_flat = direction.view(-1)

    # Ensure the dimensions match
    if activations_flat.shape[1] != direction_flat.shape[0]:
        # Resize the direction to match the activations
        direction_flat = direction_flat[:activations_flat.shape[1]]

    # Project the activations onto the direction
    projections = torch.matmul(activations_flat, direction_flat)
    return projections

def main():
    """Test the calculation of eval-awareness direction and projection."""
    # Create dummy activations for testing
    activations_base = torch.randn(1, 10, 512)
    activations_eval = torch.randn(1, 10, 512)
    direction = calculate_eval_awareness_direction(activations_base, activations_eval)
    print(f"Eval-awareness direction shape: {direction.shape}")
    projections = project_activations(activations_base, direction)
    print(f"Projections shape: {projections.shape}")

if __name__ == "__main__":
    main()
