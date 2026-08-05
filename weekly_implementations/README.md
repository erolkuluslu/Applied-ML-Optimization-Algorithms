# Weekly implementations

These notebooks are the executable theory-to-code companion to the delivered
instructor sequence. Every curated notebook follows **Goal → Setup → Steps →
Checks → Exercises → Research connection** and is designed to run offline on CPU.

## Catalog

| Week | Topic | Notebook | Status |
|---:|---|---|---|
| 1 | Foundations | `ECE567_Module1_Extended_Study_Notes.ipynb` | existing extended notebook |
| 2 | Gradient descent | `ECE567_Module2_Extended_Study_Notes.ipynb` | existing extended notebook |
| 2 | Partial alternate draft | `ECE567_Module2_Extended_Study_Notes_v2.ipynb` | retained for provenance; not the canonical Week 2 path |
| 3 | SGD and mini-batches | `ECE567_Module3_Extended_Study_Notes.ipynb` | existing extended notebook |
| 4 | Momentum and Nesterov | `ECE567_Module4_Extended_Study_Notes.ipynb` | existing extended notebook |
| 5 | Adaptive optimizers | `week_05_adaptive_optimizers.ipynb` | curated, CPU-safe |
| 6 | AdamW and training strategies | `week_06_adamw_training_strategies.ipynb` | curated, CPU-safe |
| 7 | CNN optimization | `week_07_cnn_optimization.ipynb` | curated, offline digits dataset |
| 8 | Sequence optimization | `week_08_sequence_optimization.ipynb` | curated, synthetic sequence task |
| 9 | Generative optimization | `week_09_generative_optimization.ipynb` | curated, digits + 2-D mixture |

## Run

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

To run the non-interactive source-level validation used by this repository:

```bash
python scripts/validate_repository.py
python scripts/execute_curated_notebooks.py
```

Plots are explanatory outputs. Exact floating-point results may vary slightly by
platform, but assertions, shapes, finite-value checks, and qualitative conclusions
should remain stable.
