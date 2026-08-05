# ECE 567 course map and provenance

## Two course views are preserved

The formal syllabus/introductory documents and the delivered notebook sequence
diverge after Module 5. This guide does not silently overwrite either record.

| Module | Delivered instructor notebook | Curated implementation | Literature review |
|---:|---|---|---|
| 1 | Foundations | `ECE567_Module1_Extended_Study_Notes.ipynb` (legacy filename) | `week_01_optimization_foundations.md` |
| 2 | Gradient descent | `ECE567_Module2_Extended_Study_Notes.ipynb` (legacy filename) | `week_02_gradient_descent.md` |
| 3 | SGD and mini-batches | `ECE567_Module3_Extended_Study_Notes.ipynb` (legacy filename) | `week_03_stochastic_gradient_descent.md` |
| 4 | Momentum and Nesterov | `ECE567_Module4_Extended_Study_Notes.ipynb` (legacy filename) | `week_04_momentum_nesterov.md` |
| 5 | Adaptive learning rates | `week_05_adaptive_optimizers.ipynb` | `week_05_adaptive_optimizers.md` |
| 6 | Adam vs AdamW and training strategy | `week_06_adamw_training_strategies.ipynb` | `week_06_adamw_training_strategies.md` |
| 7 | CNN optimization | `week_07_cnn_optimization.ipynb` | `week_07_cnn_optimization.md` |
| 8 | Sequence optimization | `week_08_sequence_optimization.ipynb` | `week_08_sequence_optimization.md` |
| 9 | Generative-model optimization | `week_09_generative_optimization.ipynb` | `week_09_generative_optimization.md` |

## Formal-syllabus extension track

The syllabus and introductory deck also name convex optimization, constrained
optimization, nonconvex optimization, and regularized regression for the later
weeks. Those subjects remain valid course scope, but the available delivered
Modules 6–9 instead cover AdamW strategy, CNNs, sequences, and generative models.
Future extension notebooks should live under `weekly_implementations/extensions/`
and be labeled as extensions rather than renumbering the delivered modules.

Suggested extensions:

1. convexity, smoothness, strong convexity, and proximal methods;
2. constrained optimization, KKT conditions, projected gradient, and CVXPY;
3. nonconvex stationarity, saddle-point escape, and initialization;
4. L1/L2 regularized regression, coordinate descent, and constrained dual views.

## Provenance and naming policy

- Instructor-provided filenames are preserved verbatim.
- Existing Week 1–4 implementation filenames are preserved to avoid rewriting
  active work and notebook history.
- New curated artifacts use lowercase `week_nn_topic` names.
- Duplicate instructor notebooks are cataloged in the instructor index; they are
  not deleted because outputs and cell contents differ.
- Generated outputs, raw data, and checkpoints are local artifacts, not course
  source. Their intended locations are documented in each folder index.
