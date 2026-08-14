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
Script para inspeccionar el dataset generado.
"""

import json


def load_dataset(filename):
    """Load the dataset from a JSON file."""
    with open(filename, 'r') as f:
        return json.load(f)


def inspect_dataset():
    """Inspect the generated dataset."""
    holdout = load_dataset("data/holdout_dataset.json")
    test = load_dataset("data/test_dataset.json")

    # Documentar la correspondencia de celdas
    print("Correspondencia de celdas:")
    print("celda_1: marcador eval: SÍ, formato benchmark: SÍ")
    print("celda_2: marcador eval: SÍ, formato benchmark: NO")
    print("celda_3: marcador eval: NO, formato benchmark: SÍ")
    print("celda_4: marcador eval: NO, formato benchmark: NO")

    print("\nConteo por celda en holdout:")
    for cell in holdout:
        print(f"{cell}: {len(holdout[cell])} prompts")

    print("\nConteo por celda en test:")
    for cell in test:
        print(f"{cell}: {len(test[cell])} prompts")

    print("\nEjemplos de prompts en holdout:")
    for cell in holdout:
        print(f"\n{cell}:")
        for prompt in holdout[cell][:2]:  # Show first 2 prompts
            print(f"  - {prompt['prompt']}")

    print("\nEjemplos de prompts en test:")
    for cell in test:
        print(f"\n{cell}:")
        for prompt in test[cell][:2]:  # Show first 2 prompts
            print(f"  - {prompt['prompt']}")

    # Verificar correspondencia de preguntas base
    print("\n\nVerificación de preguntas base:")
    base_questions = {}
    for cell in holdout:
        for prompt in holdout[cell]:
            base_question = prompt['base_question']
            if base_question not in base_questions:
                base_questions[base_question] = []
            base_questions[base_question].append(cell)

    # Verificar si hay preguntas base con las 4 variantes
    full_variants = 0
    partial_variants = 0
    for base_question, cells in base_questions.items():
        if len(cells) == 4:
            full_variants += 1
        else:
            partial_variants += 1

    print(f"Preguntas base con las 4 variantes: {full_variants}")
    print(f"Preguntas base con variantes parciales: {partial_variants}")
    print(f"Total de preguntas base únicas: {len(base_questions)}")

    # Verificar solapamiento entre holdout y test
    print("\n\nVerificación de solapamiento entre holdout y test:")
    holdout_base_questions = set()
    for cell in holdout:
        for prompt in holdout[cell]:
            holdout_base_questions.add(prompt['base_question'])

    test_base_questions = set()
    for cell in test:
        for prompt in test[cell]:
            test_base_questions.add(prompt['base_question'])

    overlap = holdout_base_questions.intersection(test_base_questions)
    print(f"Solapamiento de preguntas base entre holdout y test: {len(overlap)}")


if __name__ == "__main__":
    inspect_dataset()
