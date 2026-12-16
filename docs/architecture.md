# CodeLeak-AST Architecture

CodeLeak-AST performs static data-flow analysis over Python source files (`.py`) and Jupyter Notebooks (`.ipynb`) using only the Python 3.11+ standard library (`ast`, `json`, `tomllib`, `dataclasses`).

## End-to-End Analysis Pipeline

```mermaid
flowchart TD
    A["Target Files (.py / .ipynb)"] --> B["Notebook Cell Extractor (core/notebook.py)"]
    B --> C["ModuleASTVisitor & Alias Resolver (core/ast_parser.py)"]
    C --> D["Lexical SymbolTable Chain (core/symbol_table.py)"]
    C --> E["CallEvent & FunctionSummary Extraction"]
    E --> F["Cross-Module CallGraph Builder (core/call_graph.py)"]
    F --> G["Bottom-Up Fixed-Point DFG Engine (core/dfg_taint.py)"]
    G --> H["Top-Down Context Propagation"]
    H --> I["RuleEngine (CL001 - CL006)"]
    I --> J["Reporters (Text / JSON / SARIF v2.1.0)"]
```

## Core Subsystems

### 1. Notebook Extraction (`src/codeleak_ast/core/notebook.py`)
- Parses `.ipynb` JSON cell arrays and filters cells where `cell_type == "code"`.
- Sanitizes IPython line magics (`%`, `!`, `?`) and cell magics (`%%`) into comment placeholders so line offsets remain deterministic.
- Maintains a `CellLineMapping` table mapping virtual merged lines back to `(cell_index, cell_line)`.

### 2. AST Parser & Lexical Symbol Table (`core/ast_parser.py`, `core/symbol_table.py`)
- Resolves module and symbol import aliases (`import torch.nn.functional as F`, `from sklearn.preprocessing import StandardScaler as SS`) into canonical dotted names.
- Unwraps chained receiver expressions (`StandardScaler().fit_transform(X)` and `df["close"].shift(-1)`) during dotted-name resolution.
- Maintains nested lexical `SymbolTable` scopes (`Module -> Class -> Function`) tracking variable `TaintTag` sets:
  - Data state: `UNSPLIT_DATA`, `SPLIT_TRAIN_DATA`, `SPLIT_TEST_DATA`, `TARGET_VARIABLE`
  - Transformation & temporal state: `PREPROCESSOR_FITTED_UNSPLIT`, `TEMPORAL_LEAKED`
  - Deep learning state: `ACTIVATION_SIGMOID`, `ACTIVATION_SOFTMAX`, `LOSS_LOGITS_BCE`, `LOSS_CROSS_ENTROPY`, `TORCH_MODEL`, `EVAL_MODE`, `NO_GRAD_CONTEXT`
- Tracks control-flow nesting depths for `with torch.no_grad():` / `with torch.inference_mode():` blocks and validation/test loops.

### 3. Call Graph & Inter-Procedural DFG Engine (`core/call_graph.py`, `core/dfg_taint.py`)
- Constructs a directed `CallGraph` linking callers and callees across files and packages.
- Traverses functions in bottom-up post-order (up to 3 fixed-point passes) to compute `FunctionSummary` records:
  - `return_tags`: Taint tags returned by helper loaders or feature transformers.
  - `param_sink_tags`: Sinks invoked on function parameters (such as `.fit_transform(param)`).
  - `propagated_param_to_return`: Direct parameter-to-return taint flow edges.
- Propagates validation contexts (`is_validation_context`) top-down from evaluation loops into helper functions.

### 4. Rule Engine & Reporters (`rules/registry.py`, `reporters/`)
- Evaluates decoupled rules `CL001` through `CL006` over `EnrichedCallEvent` records.
- Filters diagnostics using inline `# codeleak: ignore[RULE_ID]` directives and `.codeleak.toml` / `[tool.codeleak]` configuration.
- Emits deterministic Text, JSON, or SARIF v2.1.0 output for GitHub Code Scanning Pull Request annotations.

## Data-Flow Taint Lifecycle Example

```text
1. data.py:   df = pd.read_csv("train.csv")      -> tags(load_data.return) = {UNSPLIT_DATA}
2. train.py:  raw = load_data()                  -> tags(raw) = {UNSPLIT_DATA}
3. train.py:  X = raw.drop("target", axis=1)     -> tags(X) = {UNSPLIT_DATA}
4. train.py:  X_s = StandardScaler().fit_transform(X)
              -> CL001 triggered (fit_transform receives UNSPLIT_DATA before train_test_split)
5. train.py:  X_tr, X_te, y_tr, y_te = train_test_split(X_s, y, random_state=42)
              -> tags(X_tr) = {SPLIT_TRAIN_DATA}, tags(X_te) = {SPLIT_TEST_DATA}
```