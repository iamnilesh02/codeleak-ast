from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

from codeleak_ast import analyze_source


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    expected_rules: set[str]
    source: str


BENCHMARK_CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        name="leaky_scaler_before_split",
        expected_rules={"CL001"},
        source="""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
X = df.drop("y", axis=1)
y = df["y"]
X = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
""",
    ),
    BenchmarkCase(
        name="clean_scaler_after_split",
        expected_rules=set(),
        source="""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
X = df.drop("y", axis=1)
y = df["y"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
sc = StandardScaler()
X_tr = sc.fit_transform(X_tr)
X_te = sc.transform(X_te)
""",
    ),
    BenchmarkCase(
        name="leaky_target_feature_selection",
        expected_rules={"CL001", "CL002"},
        source="""
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

X_new = SelectKBest(f_classif, k=10).fit_transform(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X_new, y, random_state=1)
""",
    ),
    BenchmarkCase(
        name="clean_target_feature_selection",
        expected_rules=set(),
        source="""
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=1)
sel = SelectKBest(f_classif, k=10)
X_tr = sel.fit_transform(X_tr, y_tr)
X_te = sel.transform(X_te)
""",
    ),
    BenchmarkCase(
        name="leaky_torch_eval_missing_nograd",
        expected_rules={"CL003"},
        source="""
def validate(model, val_loader):
    for x, y in val_loader:
        pred = model(x)
""",
    ),
    BenchmarkCase(
        name="clean_torch_eval_with_nograd",
        expected_rules=set(),
        source="""
import torch

def validate(model, val_loader):
    model.eval()
    with torch.no_grad():
        for x, y in val_loader:
            pred = model(x)
""",
    ),
    BenchmarkCase(
        name="leaky_sigmoid_bce_logits",
        expected_rules={"CL004"},
        source="""
import torch
import torch.nn as nn

criterion = nn.BCEWithLogitsLoss()
out = torch.sigmoid(model(x))
loss = criterion(out, y)
""",
    ),
    BenchmarkCase(
        name="clean_raw_logits_bce",
        expected_rules=set(),
        source="""
import torch.nn as nn

criterion = nn.BCEWithLogitsLoss()
out = model(x)
loss = criterion(out, y)
""",
    ),
    BenchmarkCase(
        name="leaky_temporal_negative_shift",
        expected_rules={"CL005"},
        source="""
import pandas as pd

df = pd.read_csv("ts.csv")
df["next_val"] = df["val"].shift(-1)
""",
    ),
    BenchmarkCase(
        name="clean_temporal_positive_lag",
        expected_rules=set(),
        source="""
import pandas as pd

df = pd.read_csv("ts.csv")
df["prev_val"] = df["val"].shift(1)
""",
    ),
    BenchmarkCase(
        name="leaky_unseeded_split",
        expected_rules={"CL006"},
        source="""
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25)
""",
    ),
    BenchmarkCase(
        name="clean_seeded_split",
        expected_rules=set(),
        source="""
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
""",
    ),
]


def run_benchmark(iterations: int = 50) -> dict[str, object]:
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    total_loc = sum(len(c.source.strip().splitlines()) for c in BENCHMARK_CASES)

    for case in BENCHMARK_CASES:
        detected = {d.rule_id for d in analyze_source(case.source)}
        if not case.expected_rules and not detected:
            tn += 1
        else:
            tp += len(case.expected_rules & detected)
            fp += len(detected - case.expected_rules)
            fn += len(case.expected_rules - detected)

    start = time.perf_counter()
    for _ in range(iterations):
        for case in BENCHMARK_CASES:
            analyze_source(case.source)
    elapsed = time.perf_counter() - start

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    loc_per_sec = int((total_loc * iterations) / elapsed) if elapsed > 0 else 0

    return {
        "cases": len(BENCHMARK_CASES),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "throughput_loc_per_sec": loc_per_sec,
    }


if __name__ == "__main__":
    results = run_benchmark()
    print(json.dumps(results, indent=2))