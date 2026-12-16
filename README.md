# CodeLeak-AST

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)
[![SARIF v2.1.0](https://img.shields.io/badge/SARIF-2.1.0-orange.svg)](src/codeleak_ast/reporters/sarif_reporter.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

**CodeLeak-AST** is an open-source, zero-dependency Python static analysis CLI and GitHub Action that detects silent machine learning engineering bugs before runtime. Built exclusively on the Python 3.11+ standard library (`ast`, `json`, `tomllib`, `dataclasses`), it combines Abstract Syntax Tree (AST) parsing, nested lexical Symbol Tables, cross-module Call Graph construction, and bottom-up fixed-point Data-Flow Graph (DFG) taint propagation to audit both Python source files (`.py`) and Jupyter Notebooks (`.ipynb`) in milliseconds.

---

## Table of Contents

- [Why CodeLeak-AST?](#why-codeleak-ast)
- [System Architecture](#system-architecture)
- [Diagnostic Rule Catalog](#diagnostic-rule-catalog)
- [Benchmark Evaluation](#benchmark-evaluation)
- [Installation](#installation)
- [CLI Usage](#cli-usage)
- [Configuration & Inline Suppression](#configuration--inline-suppression)
- [GitHub Actions & Code Scanning Integration](#github-actions--code-scanning-integration)
- [Repository Structure](#repository-structure)
- [Testing & Reproducibility](#testing--reproducibility)
- [License](#license)

---

## Why CodeLeak-AST?

Traditional linters (Ruff, Flake8, Pylint) enforce syntactic and stylistic correctness, while type checkers (Mypy, Pyright) verify structural type signatures. Neither catches semantic machine learning pipeline defects that execute without raising exceptions yet silently invalidate model evaluation metrics:

1. **Train/Test Data Leakage**: Fitting scalers, imputers, or vectorizers on unsplit datasets prior to `train_test_split` or cross-validation folds, leaking test distribution statistics into training features (Kaufman et al., *ACM TKDD*, 2012).
2. **Target Leakage**: Passing target vectors (`y`) into supervised feature selectors (`SelectKBest`, `mutual_info_classif`) or target encoders prior to splitting.
3. **Evaluation & Inference Misconfiguration**: Executing PyTorch forward passes inside validation or test loops without disabling Dropout/BatchNorm updates (`model.eval()`) or autograd graph construction (`torch.no_grad()` / `torch.inference_mode()`).
4. **Activation–Loss Mismatches**: Feeding `Sigmoid` or `Softmax` probability tensors into numerically fused logits losses (`nn.BCEWithLogitsLoss`, `nn.CrossEntropyLoss`), causing double-squashing and gradient saturation.
5. **Time-Series Lookahead Leakage**: Applying negative shifts (`df.shift(-1)`), centered rolling windows (`center=True`), or pre-split rolling/EWM aggregations across temporal boundaries.
6. **Non-Deterministic Partitioning**: Invoking stochastic splitters without an explicit `random_state`.

---

## System Architecture

CodeLeak-AST executes a deterministic four-stage static analysis pipeline with zero third-party runtime dependencies:

```mermaid
flowchart TD
    A["Input Targets (.py / .ipynb)"] --> B["Notebook Cell Extractor & Magic Sanitizer"]
    B --> C["ModuleASTVisitor & Import Alias Resolver"]
    C --> D["Nested Lexical SymbolTable Chain"]
    C --> E["CallEvent & FunctionSummary Extraction"]
    E --> F["Cross-Module CallGraph Builder"]
    F --> G["Bottom-Up Fixed-Point DFG Taint Engine"]
    G --> H["Top-Down Evaluation Context Propagation"]
    H --> I["RuleEngine (CL001 - CL006)"]
    I --> J["Reporters (Text / JSON / SARIF v2.1.0)"]
```

- **Notebook Extraction (`core/notebook.py`)**: Parses `.ipynb` JSON cell arrays, filters executable code cells, sanitizes IPython line/cell magics (`%`, `%%`, `!`, `?`) into comment placeholders, and maintains a `CellLineMapping` table so diagnostics map cleanly back to exact cell line numbers.
- **AST Parser & Symbol Table (`core/ast_parser.py`, `core/symbol_table.py`)**: Resolves import aliases (`import torch.nn.functional as F`, `from sklearn.preprocessing import StandardScaler as SS`) and chained receiver expressions (`StandardScaler().fit_transform(X)`, `df["close"].shift(-1)`) into canonical symbols while propagating `TaintTag` states across lexical scopes.
- **Call Graph & Inter-Procedural DFG (`core/call_graph.py`, `core/dfg_taint.py`)**: Orders functions in bottom-up post-order and runs fixed-point summarization (`FunctionSummary`) to propagate return taints, parameter sinks, and validation contexts across helper functions and module boundaries.
- **Architectural Reference**: See [docs/architecture.md](docs/architecture.md) for detailed subsystem specifications and taint lifecycle traces.

---

## Diagnostic Rule Catalog

| Rule ID | Name | Severity | Bug Pattern Detected |
| :--- | :--- | :--- | :--- |
| **CL001** | `pre-split-preprocessing-leakage` | `ERROR` | `.fit()` or `.fit_transform()` invoked on an unsplit dataset (directly or via helper function) prior to `train_test_split` or CV splitters. |
| **CL002** | `pre-split-target-leakage` | `ERROR` | Target variable (`y`, `target`, `label`) passed into feature selection, encoding, or correlation routines before data splitting. |
| **CL003** | `missing-eval-or-no-grad` | `WARNING` | PyTorch model forward pass executed inside validation/test loops or evaluation functions without `model.eval()` or `torch.no_grad()` / `torch.inference_mode()`. |
| **CL004** | `activation-loss-mismatch` | `ERROR` | `Sigmoid` or `Softmax` probability outputs passed into logits-expecting loss functions (`BCEWithLogitsLoss`, `CrossEntropyLoss`). |
| **CL005** | `time-series-temporal-leakage` | `ERROR` | Lookahead `shift(-k)`, centered rolling windows (`center=True`), or full-series rolling/EWM transforms computed prior to train/test splitting. |
| **CL006** | `unseeded-stochastic-split` | `WARNING` | Stochastic partitioners (`train_test_split`, `ShuffleSplit`) invoked without an explicit `random_state` seed. |

---

## Benchmark Evaluation

Evaluated via `benchmarks/run_benchmark.py` across a 30-pipeline benchmark corpus spanning scikit-learn preprocessing/feature-selection workflows, PyTorch training/evaluation loops, and pandas time-series pipelines:

| Evaluation Metric | Result |
| :--- | :--- |
| **Total Benchmark Pipelines** | 30 (17 leaky, 13 clean) |
| **Precision** | 1.0000 |
| **Recall** | 1.0000 |
| **F1 Score** | 1.0000 |
| **False-Positive Rate (FPR)** | 0.0000 |
| **Analysis Throughput** | >10,000 LOC/sec (pure Python stdlib) |

---

## Installation

Install directly from source in editable mode (Python 3.11+ required):

```bash
git clone [https://github.com/iamnilesh02/codeleak-ast.git](https://github.com/iamnilesh02/codeleak-ast.git)
cd codeleak-ast
pip install -e ".[dev]"
```

---

## CLI Usage

Scan individual scripts, Jupyter Notebooks, or entire project directories:

```bash
# Scan a directory recursively (.py and .ipynb files)
codeleak src/

# Scan a Jupyter Notebook
codeleak experiments/baseline.ipynb

# Emit machine-readable JSON diagnostics
codeleak train.py --format json

# Generate SARIF v2.1.0 output for GitHub Code Scanning
codeleak . --format sarif --output codeleak-results.sarif

# Ignore specific rules or fail only on ERROR severity
codeleak src/ --ignore CL006 --errors-only
```

### Exit Codes

| Exit Code | Meaning |
| :--- | :--- |
| `0` | Clean scan — zero diagnostics reported (or warnings only when `--errors-only` is passed). |
| `1` | One or more ML leakage or anti-pattern diagnostics detected. |
| `2` | Syntax error in target Python file, missing path, or I/O failure. |

---

## Configuration & Inline Suppression

### Inline Suppression

Suppress specific rules or all rules on an individual line using standard Python comments:

```python
X_scaled = StandardScaler().fit_transform(X)  # codeleak: ignore[CL001]
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)  # codeleak: ignore
```

### Project Configuration (`pyproject.toml` or `.codeleak.toml`)

Configure project-wide exclusions, ignored rules, and severity overrides without extra dependencies (parsed via standard library `tomllib`):

```toml
[tool.codeleak]
ignore = ["CL006"]
exclude = ["notebooks_archive", "legacy"]
fail_on_warning = false

[tool.codeleak.severity]
CL003 = "ERROR"
```

---

## GitHub Actions & Code Scanning Integration

Add CodeLeak-AST to any repository to annotate Pull Requests directly in the **GitHub Security -> Code Scanning** tab using `action.yml`:

```yaml
name: ML Static Analysis

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  codeleak:
    runs-on: ubuntu-latest
    permissions:
      security-events: write
      contents: read
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Run CodeLeak-AST Scanner
        uses: iamnilesh02/codeleak-ast@v0.2.0
        with:
          paths: "src notebooks"
          errors-only: "false"
          sarif-output: "codeleak-results.sarif"
```

---

## Repository Structure

```text
codeleak-ast/
├── .github/workflows/ci.yml           # Python 3.11–3.13 CI matrix & self-scan
├── action.yml                         # Composite GitHub Action with SARIF upload
├── pyproject.toml                     # PEP 621 zero-dependency package metadata
├── docs/architecture.md               # Call Graph & DFG taint engine design doc
├── benchmarks/run_benchmark.py        # 30-pipeline Precision/Recall/Throughput suite
├── src/codeleak_ast/
│   ├── cli.py                         # CLI entrypoint & exit-code controller
│   ├── config.py                      # tomllib configuration loader
│   ├── core/
│   │   ├── models.py                  # Diagnostic, TaintTag, CallEvent, FunctionSummary
│   │   ├── symbol_table.py            # Lexical scope chain & taint state tracker
│   │   ├── notebook.py                # Zero-dependency .ipynb cell extractor
│   │   ├── ast_parser.py              # AST visitor, alias & chained-call resolver
│   │   ├── call_graph.py              # Cross-module Call Graph & post-order sorter
│   │   └── dfg_taint.py               # Fixed-point inter-procedural DFG engine
│   ├── rules/
│   │   ├── registry.py                # Rule protocol, deduplication & ignore filter
│   │   └── cl001_*.py .. cl006_*.py   # Modular ML bug detection rules
│   └── reporters/
│       ├── text_reporter.py           # Terminal diagnostic formatter
│       ├── json_reporter.py           # Structured JSON summary formatter
│       └── sarif_reporter.py          # SARIF v2.1.0 schema generator
└── tests/                             # Unit & integration pytest suites
```

---

## Testing & Reproducibility

Run the automated test suite, execute the 30-case benchmark harness, and self-lint the codebase:

```bash
pytest -v
python benchmarks/run_benchmark.py
codeleak src tests
```

---

## License

Released under the [MIT License](LICENSE).