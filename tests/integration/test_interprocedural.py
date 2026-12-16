from __future__ import annotations

from pathlib import Path

from codeleak_ast import analyze_files


def test_cross_file_unsplit_data_and_preprocessing_leak(project_dir: Path) -> None:
    data_py = project_dir / "data.py"
    features_py = project_dir / "features.py"
    train_py = project_dir / "train.py"

    data_py.write_text(
        """
import pandas as pd

def load_raw_data():
    return pd.read_csv("customers.csv")
""",
        encoding="utf-8",
    )

    features_py.write_text(
        """
from sklearn.preprocessing import StandardScaler

def normalize_features(matrix):
    scaler = StandardScaler()
    return scaler.fit_transform(matrix)
""",
        encoding="utf-8",
    )

    train_py.write_text(
        """
from sklearn.model_selection import train_test_split
from data import load_raw_data
from features import normalize_features

df = load_raw_data()
X = df.drop("churn", axis=1)
y = df["churn"]
X_scaled = normalize_features(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, random_state=42)
""",
        encoding="utf-8",
    )

    diagnostics = analyze_files([data_py, features_py, train_py], root=project_dir)
    rule_ids = [d.rule_id for d in diagnostics]
    assert "CL001" in rule_ids