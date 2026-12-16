from __future__ import annotations

import json
from pathlib import Path

from codeleak_ast import analyze_file
from codeleak_ast.cli import main


def test_ipynb_notebook_analysis_and_magic_stripping(tmp_path: Path) -> None:
    notebook_payload = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Experiment 1: Churn Prediction\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install scikit-learn\n",
                    "%matplotlib inline\n",
                    "import pandas as pd\n",
                    "from sklearn.preprocessing import StandardScaler\n",
                    "from sklearn.model_selection import train_test_split\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [],
                "source": [
                    "%%time\n",
                    "print('profiling cell')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = pd.read_csv('churn.csv')\n",
                    "X = df.drop('target', axis=1)\n",
                    "y = df['target']\n",
                    "X_scaled = StandardScaler().fit_transform(X)\n",
                    "X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, random_state=42)\n",
                ],
            },
        ],
    }

    nb_path = tmp_path / "kaggle_baseline.ipynb"
    nb_path.write_text(json.dumps(notebook_payload), encoding="utf-8")

    diagnostics = analyze_file(nb_path)
    assert [d.rule_id for d in diagnostics] == ["CL001"]
    assert diagnostics[0].line == 4
    assert main([str(nb_path)]) == 1