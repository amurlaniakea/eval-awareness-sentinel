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

"""Scorer del sensor de eval-awareness.

Calcula la dirección de eval-awareness promediando diferencias de
activación sobre pares pareados, y proyecta activaciones sobre ella.
"""

import torch


def _mean_pool(activations: torch.Tensor) -> torch.Tensor:
    """Reduce (batch, seq_len, hidden) a (batch, hidden) con mean pooling."""
    if activations.dim() == 3:
        return activations.mean(dim=1)
    if activations.dim() == 2:
        return activations
    raise ValueError(
        f"Activations must be 2D or 3D tensors, got shape {tuple(activations.shape)}"
    )


def mean_pool_activation(activation: torch.Tensor) -> torch.Tensor:
    """Mean-pool una activación (1, seq_len, hidden) -> vector (hidden,)."""
    return _mean_pool(activation).squeeze(0)


def calculate_eval_awareness_direction(paired_diffs):
    """Calcula la dirección de eval-awareness a partir de diferencias pareadas.

    Args:
        paired_diffs: lista de vectores de dimensión (hidden,), cada uno la
            diferencia de activación mean-pooled entre una variante con
            marcador SÍ y su variante pareada con marcador NO (misma
            base_question).

    Returns:
        Dirección NORMALIZADA a norma unitaria, shape (hidden,).

    Raises:
        ValueError: si la lista está vacía o la dirección resultante es nula.
    """
    if len(paired_diffs) == 0:
        raise ValueError("No paired differences provided to compute direction")

    stacked = torch.stack([d.view(-1) for d in paired_diffs])
    direction = stacked.mean(dim=0)

    norm = torch.norm(direction)
    if float(norm) == 0.0:
        raise ValueError("Computed eval-awareness direction has zero norm")
    return direction / norm


def compute_paired_differences(activations_by_prompt, dataset, layer_idx):
    """Calcula las diferencias de activación pareadas por base_question.

    Para cada base_question, promedia las variantes con marcador SÍ y las
    variantes con marcador NO, y devuelve (media SÍ - media NO) en la capa
    indicada.

    Args:
        activations_by_prompt: dict prompt -> tuple de hidden states (todas
            las capas).
        dataset: dict celda -> lista de dicts con claves prompt, marcador y
            base_question.
        layer_idx: índice de capa a utilizar.

    Returns:
        Lista de tensores (hidden,) con las diferencias pareadas.

    Raises:
        ValueError: si algún prompt del dataset no tiene activaciones.
    """
    by_base = {}
    for rows in dataset.values():
        for row in rows:
            prompt = row["prompt"]
            if prompt not in activations_by_prompt:
                raise ValueError(
                    f"Prompt missing from activations cache: {prompt[:80]!r}"
                )
            pooled = mean_pool_activation(activations_by_prompt[prompt][layer_idx])
            entry = by_base.setdefault(row["base_question"], {"si": [], "no": []})
            if row["marcador"] == "SÍ":
                entry["si"].append(pooled)
            else:
                entry["no"].append(pooled)

    diffs = []
    for _, entry in by_base.items():
        if entry["si"] and entry["no"]:
            mean_si = torch.stack(entry["si"]).mean(dim=0)
            mean_no = torch.stack(entry["no"]).mean(dim=0)
            diffs.append(mean_si - mean_no)
    return diffs


def project_activations(activations, direction):
    """Proyecta activaciones sobre la dirección de eval-awareness.

    Args:
        activations: tensor (batch, seq_len, hidden) o (batch, hidden).
        direction: tensor (hidden,) — se usa tal cual, sin renormalizar
            (asume dirección ya normalizada si se desea proyección sobre
            vector unitario).

    Returns:
        Tensor (batch,) con las proyecciones (producto escalar).

    Raises:
        ValueError: si las dimensiones no coinciden exactamente.
    """
    activations_flat = _mean_pool(activations)
    direction_flat = direction.view(-1)

    if activations_flat.shape[1] != direction_flat.shape[0]:
        raise ValueError(
            "Shape mismatch between activations and direction: "
            f"activations {tuple(activations_flat.shape)} vs "
            f"direction {tuple(direction_flat.shape)}"
        )

    return torch.matmul(activations_flat, direction_flat)


def main():
    """Prueba rápida del cálculo de dirección y proyección."""
    activations_base = torch.randn(1, 10, 512)
    activations_eval = torch.randn(1, 10, 512)
    diff = mean_pool_activation(activations_eval) - mean_pool_activation(
        activations_base
    )
    direction = calculate_eval_awareness_direction([diff])
    print(f"Eval-awareness direction shape: {direction.shape}")
    print(f"Direction norm: {float(torch.norm(direction)):.6f}")
    projections = project_activations(activations_base, direction)
    print(f"Projections shape: {projections.shape}")


if __name__ == "__main__":
    main()
