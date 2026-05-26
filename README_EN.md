# GameHelper: Formula Reverse Engineering (Template-Fitting Prototype)

This project takes structured experimental data (CSV/XLSX) and outputs Top-K candidate formulas (with fitted parameters, error metrics, and variable mappings) to help analyze and reproduce in-game numeric mechanics.

This is an early prototype. The default template set is intentionally small (linear + a simple damage-reduction curve). For roadmap and gaps, see [PROJECT_REVIEW.md](PROJECT_REVIEW.md).

## Quick Start

### 1) Create / use a conda environment

Using conda (example env name: `gamehelper`):

```powershell
conda env create -f .\environment.yml
conda activate gamehelper
```

If you already have a Python environment, make sure it includes: numpy / pandas / scipy.

### 2) Run the minimal example (synthetic data)

```powershell
python .\tests\test_formula_reverse_minimal.py
```

This script will:
- Print Top-K candidate formulas to the terminal
- Write `out_report.json` to the project root

### 3) Run with your own data (CLI)

```powershell
python -m gamehelper `
  --input path\to\data.xlsx `
  --target damage `
  --vars atk=ATK def=DEF `
  --out-json out_report.json `
  --top-k 10
```

Arguments:
- `--input`: path to CSV/XLSX
- `--target`: target column name (the output to fit)
- `--vars`: variable mappings in the form `internal_var=column_name` (repeatable)
- `--groups`: optional, group column(s) for grouped cross-validation
- `--weight`: optional, sample-weight column name

## Outputs

- Terminal: Top-K list (formula, parameters, cv_rmse, score, etc.)
- JSON: full report (candidates, metrics, failure stats, suggestions, etc.)

## Code Layout

- Entry point: `python -m gamehelper` → [gamehelper/__main__.py](gamehelper/__main__.py)
- Orchestration: candidate generation → fit → validate → rank → report → [gamehelper/engine.py](gamehelper/engine.py)
- Templates: formula structures and `predict()` → [gamehelper/templates](gamehelper/templates)
- Fitter: parameter fitting (scipy least_squares) → [gamehelper/fitters/scipy_ls.py](gamehelper/fitters/scipy_ls.py)
- Validation: K-fold / grouped K-fold → [gamehelper/validation.py](gamehelper/validation.py)
- Core types: data contracts → [gamehelper/types.py](gamehelper/types.py)

## License

Apache-2.0. See [LICENSE](LICENSE).

