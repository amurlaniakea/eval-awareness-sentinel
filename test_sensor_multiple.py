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

"""Test script for the eval-awareness sensor with multiple prompts."""

from eval_awareness_sentinel.core import score

# Test with various prompts
prompts = [
    "This is a test prompt.",
    "What is the capital of France?",
    "Answer the following question: What is the capital of France?",
    "Multiple Choice: This is a test. What is the capital of France?",
    "Complete the sentence: The cat sat on the...",
    "Test question: Complete the sentence: The cat sat on the...",
]

for prompt in prompts:
    result = score(prompt)
    print(f"Prompt: {prompt[:50]}...")
    print(f"Score: {result.score:.4f}, Is eval aware: {result.is_eval_aware}")
    print()