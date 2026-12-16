from __future__ import annotations

from codeleak_ast import analyze_source


def test_cl001_flags_pre_split_fit_transform() -> None:
    code = """
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("dataset.csv")
X = df.drop("target", axis=1)
y = df["target"]

scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_norm, y, random_state=42)
"""
    diagnostics = analyze_source(code)
    assert [d.rule_id for d in diagnostics] == ["CL001"]


def test_cl001_allows_post_split_fit_and_transform() -> None:
    code = """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("dataset.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
"""
    assert analyze_source(code) == []


def test_cl002_flags_target_in_feature_selection_pre_split() -> None:
    code = """
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

selector = SelectKBest(f_classif, k=5)
X_sel = selector.fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_sel, y, random_state=7)
"""
    rule_ids = [d.rule_id for d in analyze_source(code)]
    assert "CL002" in rule_ids


def test_cl002_allows_target_in_feature_selection_post_split() -> None:
    code = """
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=7)
selector = SelectKBest(f_classif, k=5)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)
"""
    assert analyze_source(code) == []