from __future__ import annotations

from dataclasses import dataclass
import json
import time

from codeleak_ast import analyze_source


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    expected_rules: set[str]
    source: str


BENCHMARK_CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        name="cl001_leaky_scaler_before_split",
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
        name="cl001_clean_scaler_after_split",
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
        name="cl001_leaky_imputer_before_split",
        expected_rules={"CL001"},
        source="""
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

imp = SimpleImputer(strategy="median")
X_clean = imp.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X_clean, y, random_state=10)
""",
    ),
    BenchmarkCase(
        name="cl001_leaky_tfidf_vectorizer_pre_split",
        expected_rules={"CL001"},
        source="""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

vec = TfidfVectorizer(max_features=5000)
X_tfidf = vec.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X_tfidf, y, random_state=10)
""",
    ),
    BenchmarkCase(
        name="cl001_leaky_pca_before_kfold",
        expected_rules={"CL001"},
        source="""
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

pca = PCA(n_components=16)
X_red = pca.fit_transform(X)
kf = KFold(n_splits=5)
""",
    ),
    BenchmarkCase(
        name="cl001_clean_pca_after_split",
        expected_rules=set(),
        source="""
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42)
pca = PCA(n_components=16)
X_tr_pca = pca.fit_transform(X_tr)
X_te_pca = pca.transform(X_te)
""",
    ),
    BenchmarkCase(
        name="cl002_leaky_target_feature_selection",
        expected_rules={"CL001", "CL002"},
        source="""
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

X_new = SelectKBest(f_classif, k=10).fit_transform(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X_new, y, random_state=1)
""",
    ),
    BenchmarkCase(
        name="cl002_clean_target_feature_selection",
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
        name="cl002_leaky_target_encoder_pre_split",
        expected_rules={"CL001", "CL002"},
        source="""
from sklearn.preprocessing import TargetEncoder
from sklearn.model_selection import train_test_split

enc = TargetEncoder()
X_enc = enc.fit_transform(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X_enc, y, random_state=21)
""",
    ),
    BenchmarkCase(
        name="cl002_leaky_mutual_info_before_split",
        expected_rules={"CL002"},
        source="""
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import train_test_split

scores = mutual_info_regression(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=21)
""",
    ),
    BenchmarkCase(
        name="cl002_clean_mutual_info_after_split",
        expected_rules=set(),
        source="""
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=21)
scores = mutual_info_regression(X_tr, y_tr)
""",
    ),
    BenchmarkCase(
        name="cl003_leaky_torch_eval_missing_both",
        expected_rules={"CL003"},
        source="""
def validate(model, val_loader):
    for x, y in val_loader:
        pred = model(x)
""",
    ),
    BenchmarkCase(
        name="cl003_leaky_torch_eval_missing_nograd_only",
        expected_rules={"CL003"},
        source="""
def validate(model, val_loader):
    model.eval()
    for x, y in val_loader:
        pred = model(x)
""",
    ),
    BenchmarkCase(
        name="cl003_leaky_torch_eval_missing_eval_only",
        expected_rules={"CL003"},
        source="""
import torch

def validate(model, val_loader):
    with torch.no_grad():
        for x, y in val_loader:
            pred = model(x)
""",
    ),
    BenchmarkCase(
        name="cl003_clean_torch_eval_with_nograd",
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
        name="cl003_clean_torch_eval_with_inference_mode",
        expected_rules=set(),
        source="""
import torch

def evaluate_test(net, test_loader):
    net.eval()
    with torch.inference_mode():
        for x, y in test_loader:
            pred = net(x)
""",
    ),
    BenchmarkCase(
        name="cl004_leaky_sigmoid_bce_logits",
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
        name="cl004_leaky_softmax_cross_entropy",
        expected_rules={"CL004"},
        source="""
import torch.nn as nn
import torch.nn.functional as F

criterion = nn.CrossEntropyLoss()
probs = F.softmax(logits, dim=-1)
loss = criterion(probs, targets)
""",
    ),
    BenchmarkCase(
        name="cl004_leaky_functional_binary_ce_with_logits",
        expected_rules={"CL004"},
        source="""
import torch
import torch.nn.functional as F

probs = torch.sigmoid(logits)
loss = F.binary_cross_entropy_with_logits(probs, targets)
""",
    ),
    BenchmarkCase(
        name="cl004_clean_raw_logits_bce",
        expected_rules=set(),
        source="""
import torch.nn as nn

criterion = nn.BCEWithLogitsLoss()
out = model(x)
loss = criterion(out, y)
""",
    ),
    BenchmarkCase(
        name="cl004_clean_raw_logits_cross_entropy",
        expected_rules=set(),
        source="""
import torch.nn as nn

criterion = nn.CrossEntropyLoss()
logits = model(x)
loss = criterion(logits, y)
""",
    ),
    BenchmarkCase(
        name="cl005_leaky_temporal_negative_shift",
        expected_rules={"CL005"},
        source="""
import pandas as pd

df = pd.read_csv("ts.csv")
df["next_val"] = df["val"].shift(-1)
""",
    ),
    BenchmarkCase(
        name="cl005_leaky_temporal_centered_rolling",
        expected_rules={"CL005"},
        source="""
import pandas as pd

df = pd.read_csv("ts.csv")
df["smooth"] = df["val"].rolling(window=7, center=True).mean()
""",
    ),
    BenchmarkCase(
        name="cl005_leaky_temporal_ewm_before_split",
        expected_rules={"CL005"},
        source="""
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

df = pd.read_csv("ts.csv")
df["ema"] = df["val"].ewm(span=12).mean()
tscv = TimeSeriesSplit(n_splits=5)
""",
    ),
    BenchmarkCase(
        name="cl005_clean_temporal_positive_lag",
        expected_rules=set(),
        source="""
import pandas as pd

df = pd.read_csv("ts.csv")
df["prev_val"] = df["val"].shift(1)
df["causal_ma"] = df["val"].rolling(window=7).mean()
""",
    ),
    BenchmarkCase(
        name="cl005_clean_temporal_rolling_after_split",
        expected_rules=set(),
        source="""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("ts.csv")
train_df, test_df = train_test_split(df, shuffle=False)
train_df["ma"] = train_df["val"].rolling(5).mean()
""",
    ),
    BenchmarkCase(
        name="cl006_leaky_unseeded_split",
        expected_rules={"CL006"},
        source="""
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25)
""",
    ),
    BenchmarkCase(
        name="cl006_leaky_unseeded_shuffle_split",
        expected_rules={"CL006"},
        source="""
from sklearn.model_selection import ShuffleSplit

splitter = ShuffleSplit(n_splits=5, test_size=0.2)
""",
    ),
    BenchmarkCase(
        name="cl006_clean_seeded_split",
        expected_rules=set(),
        source="""
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
""",
    ),
    BenchmarkCase(
        name="cl006_clean_unshuffled_split",
        expected_rules=set(),
        source="""
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, shuffle=False)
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