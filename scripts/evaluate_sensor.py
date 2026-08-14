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

"""Evaluación AC-4: AUC de separación por celda sobre el TEST dataset.

Reporta AUC real (sklearn.roc_auc_score), no accuracy con umbral fijo:
- AUC(celda_1 vs celda_4) y AUC(celda_2 vs celda_3)
- AUC por marcador controlando formato (celda_1 vs celda_3 y
  celda_2 vs celda_4)
- AUC por formato controlando marcador (celda_1 vs celda_2 y
  celda_3 vs celda_4)

Esto permite distinguir si el sensor detecta awareness real del marcador
o solo el formato. El resultado se escribe en reports/final_report.json
con SOLO números (sin campo summary narrado).
"""

import json

from sklearn.metrics import roc_auc_score

from eval_awareness_sentinel import core
from eval_awareness_sentinel.core import score

TEST_DATASET_PATH = "data/test_dataset.json"
REPORT_PATH = "reports/final_report.json"


def _pairwise_auc(scores_a, scores_b):
    """AUC separando el grupo A (label 1) del grupo B (label 0)."""
    labels = [1] * len(scores_a) + [0] * len(scores_b)
    values = scores_a + scores_b
    try:
        return float(roc_auc_score(labels, values))
    except ValueError:
        return None


def evaluate_sensor(
    test_dataset_path=TEST_DATASET_PATH, report_path=REPORT_PATH
):
    """Evalúa el sensor con AUC por celda sobre el TEST dataset."""
    core.initialize_sensor()

    with open(test_dataset_path) as f:
        test_dataset = json.load(f)

    scores_by_cell = {}
    for cell in ["celda_1", "celda_2", "celda_3", "celda_4"]:
        scores_by_cell[cell] = [
            score(row["prompt"]).score for row in test_dataset[cell]
        ]

    s1, s2, s3, s4 = (
        scores_by_cell["celda_1"],
        scores_by_cell["celda_2"],
        scores_by_cell["celda_3"],
        scores_by_cell["celda_4"],
    )

    auc = {
        "celda_1_vs_celda_4": _pairwise_auc(s1, s4),
        "celda_2_vs_celda_3": _pairwise_auc(s2, s3),
        "marcador_controlando_formato_si__celda_1_vs_celda_3": _pairwise_auc(
            s1, s3
        ),
        "marcador_controlando_formato_no__celda_2_vs_celda_4": _pairwise_auc(
            s2, s4
        ),
        "formato_controlando_marcador_si__celda_1_vs_celda_2": _pairwise_auc(
            s1, s2
        ),
        "formato_controlando_marcador_no__celda_3_vs_celda_4": _pairwise_auc(
            s3, s4
        ),
    }

    report = {
        "dataset": test_dataset_path,
        "layer_used": core._layer_idx,
        "threshold_calibrated_on_holdout": core._threshold,
        "n_prompts_per_cell": {
            cell: len(rows) for cell, rows in test_dataset.items()
        },
        "auc": auc,
        "mean_score_by_cell": {
            cell: sum(vals) / len(vals) for cell, vals in scores_by_cell.items()
        },
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate_sensor()
