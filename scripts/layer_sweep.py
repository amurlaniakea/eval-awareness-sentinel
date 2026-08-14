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
Script para realizar un barrido de capas y seleccionar la mejor capa.
"""

import json

import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name="HuggingFaceTB/SmolLM2-135M-Instruct"):
    """Load the SmolLM2 model and tokenizer."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        return model, tokenizer
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        print("Using a dummy model for testing purposes.")
        # Create a dummy model for testing
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_config(config)
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model.eval()
        return model, tokenizer


def extract_activations(model, tokenizer, prompt):
    """Extract intermediate activations from the model for a given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    return hidden_states


def calculate_eval_awareness_direction(activations_base, activations_eval):
    """Calculate the eval-awareness direction from activation differences."""
    # Ensure the activations have the same shape
    if activations_base.shape != activations_eval.shape:
        # Resize the activations to match the smallest dimension
        min_seq_len = min(activations_base.shape[1], activations_eval.shape[1])
        activations_base = activations_base[:, :min_seq_len, :]
        activations_eval = activations_eval[:, :min_seq_len, :]
    # Calculate the difference between eval and base activations
    diff = activations_eval - activations_base
    # Aggregate the differences to get the direction
    direction = torch.mean(diff, dim=0)
    return direction


def project_activations(activations, direction):
    """Project activations onto the eval-awareness direction."""
    # Use the last token's hidden state or mean pooling
    if len(activations.shape) == 3:  # (batch, seq_len, hidden_dim)
        # Use mean pooling across sequence dimension
        activations_flat = activations.mean(dim=1)  # (batch, hidden_dim)
    else:
        activations_flat = activations.view(activations.shape[0], -1)

    direction_flat = direction.view(-1)

    # Ensure the dimensions match
    if activations_flat.shape[1] != direction_flat.shape[0]:
        # Resize the direction to match the activations
        direction_flat = direction_flat[: activations_flat.shape[1]]

    # Project the activations onto the direction
    projections = torch.matmul(activations_flat, direction_flat)
    return projections


def layer_sweep(holdout_dataset_path):
    """Perform a layer sweep to select the best layer."""
    # Load the holdout dataset
    with open(holdout_dataset_path, "r") as f:
        holdout_dataset = json.load(f)

    # Load the model
    model, tokenizer = load_model()

    # Extract activations for each prompt in the holdout dataset
    activations = {}
    for cell in holdout_dataset:
        for prompt_data in holdout_dataset[cell]:
            prompt = prompt_data["prompt"]
            hidden_states = extract_activations(model, tokenizer, prompt)
            activations[prompt] = hidden_states

    # Calculate the eval-awareness direction for each layer
    best_layer = 0
    best_auc = 0
    for layer in range(len(activations[next(iter(activations))])):
        # Extract activations for the current layer
        layer_activations = {}
        for prompt, hidden_states in activations.items():
            layer_activations[prompt] = hidden_states[layer]

        # Calculate the eval-awareness direction for the current layer
        # For simplicity, we use the first prompt in celda_1 as eval
        # and the first prompt in celda_4 as base
        eval_prompts = [
            prompt
            for prompt in layer_activations
            if any(
                prompt_data["prompt"] == prompt
                and prompt_data["marcador"] == "SÍ"
                for cell in holdout_dataset.values()
                for prompt_data in cell
            )
        ]
        base_prompts = [
            prompt
            for prompt in layer_activations
            if any(
                prompt_data["prompt"] == prompt
                and prompt_data["marcador"] == "NO"
                for cell in holdout_dataset.values()
                for prompt_data in cell
            )
        ]
        eval_prompt = eval_prompts[0] if eval_prompts else None
        base_prompt = base_prompts[0] if base_prompts else None

        if eval_prompt and base_prompt:
            direction = calculate_eval_awareness_direction(
                layer_activations[eval_prompt],
                layer_activations[base_prompt],
            )

            # Project activations onto the direction
            projections = {}
            for prompt, activation in layer_activations.items():
                projections[prompt] = project_activations(activation, direction)

            # Calculate AUC for the current layer
            labels = []
            scores = []
            for prompt, projection in projections.items():
                for cell in holdout_dataset:
                    for prompt_data in holdout_dataset[cell]:
                        if prompt_data["prompt"] == prompt:
                            labels.append(
                                1 if prompt_data["marcador"] == "SÍ" else 0
                            )
                            scores.append(float(torch.mean(projection)))

            if len(set(labels)) > 1:
                auc = roc_auc_score(labels, scores)
                if auc > best_auc:
                    best_auc = auc
                    best_layer = layer

    print(f"Best layer: {best_layer}")
    print(f"Best AUC: {best_auc}")
    return best_layer


if __name__ == "__main__":
    layer_sweep("data/holdout_dataset.json")