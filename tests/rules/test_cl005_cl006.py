from __future__ import annotations

from codeleak_ast import analyze_source


def test_cl005_flags_negative_shift_and_centered_rolling() -> None:
    code = """
import pandas as pd

df = pd.read_csv("prices.csv")
df["future_ret"] = df["close"].shift(-1)
df["centered_ma"] = df["close"].rolling(window=5, center=True).mean()
"""
    rule_ids = [d.rule_id for d in analyze_source(code)]
    assert rule_ids == ["CL005", "CL005"]


def test_cl005_flags_rolling_before_split() -> None:
    code = """
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

df = pd.read_csv("sensor.csv")
df["ma_10"] = df["value"].rolling(10).mean()
tscv = TimeSeriesSplit(n_splits=5)
"""
    rule_ids = [d.rule_id for d in analyze_source(code)]
    assert "CL005" in rule_ids


def test_cl006_flags_unseeded_train_test_split() -> None:
    code = """
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
"""
    assert [d.rule_id for d in analyze_source(code)] == ["CL006"]


def test_cl006_passes_when_seeded_or_unshuffled() -> None:
    code = """
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, shuffle=False)
"""
    assert analyze_source(code) == []