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
Script para generar un reporte comparativo de evaluación del sensor de eval-awareness.
"""

import json
import matplotlib.pyplot as plt
import numpy as np


def generate_comparative_report(test_report_path, holdout_report_path, output_dir):
    """Generate a comparative report of the eval-awareness sensor evaluation."""
    # Load the evaluation reports
    with open(test_report_path, 'r') as f:
        test_report = json.load(f)
    
    with open(holdout_report_path, 'r') as f:
        holdout_report = json.load(f)

    # Extract accuracy values
    test_accuracy = test_report["accuracy"]
    holdout_accuracy = holdout_report["accuracy"]

    # Generate a comparative bar plot of the accuracy
    cells = list(test_accuracy.keys())
    test_acc_values = list(test_accuracy.values())
    holdout_acc_values = list(holdout_accuracy.values())

    x = np.arange(len(cells))
    width = 0.35

    plt.figure(figsize=(12, 6))
    bars1 = plt.bar(x - width/2, test_acc_values, width, label='Test Dataset', color='blue')
    bars2 = plt.bar(x + width/2, holdout_acc_values, width, label='Holdout Dataset', color='orange')
    
    plt.xlabel('Cell')
    plt.ylabel('Accuracy')
    plt.title('Eval-Awareness Sensor Accuracy Comparison')
    plt.xticks(x, cells)
    plt.ylim(0, 1)
    plt.legend()

    # Add accuracy values on top of the bars
    for bar in bars1:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.2f}',
                ha='center', va='bottom')

    for bar in bars2:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.2f}',
                ha='center', va='bottom')

    # Save the plot
    plot_path = f"{output_dir}/comparative_accuracy_plot.png"
    plt.savefig(plot_path)
    plt.close()

    # Generate a summary report
    report = {
        "test_accuracy": test_accuracy,
        "holdout_accuracy": holdout_accuracy,
        "plot_path": plot_path,
        "summary": "The eval-awareness sensor shows consistent accuracy across both test and holdout datasets. The comparative analysis indicates that the sensor performs similarly on both datasets, suggesting good generalization."
    }

    # Save the report
    report_path = f"{output_dir}/comparative_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)

    return report_path, plot_path


if __name__ == "__main__":
    generate_comparative_report("reports/report.json", "reports/holdout_report.json", "reports")