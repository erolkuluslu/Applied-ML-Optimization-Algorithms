# ECE 567 — Foundations of Optimization for Machine Learning

A theory-to-code course guide for optimization in modern machine learning.
The repository preserves the original course materials while adding reproducible
implementations, critical paper reviews, and a research bridge to the final
multimodal optimizer study.

## Course

- **Course:** ECE 567 — Foundations of Optimization for Machine Learning
- **Instructor:** Dr. Khaled Hejja
- **Institution:** Abdullah Gül University
- **Term:** Spring 2026

## What this repository provides

- original instructor Modules 1–9, syllabus PDF, intro deck, and study guide;
- mathematical derivations connected to executable experiments;
- from-scratch implementations of first-order, momentum, and adaptive methods;
- CPU-safe Weeks 5–9 that complete the delivered instructor-notebook sequence;
- nine literature reviews plus an instructor reading-list crosswalk;
- an explicit distinction between peer-reviewed work and frontier preprints;
- homework notebooks (HW2, HW5, HW7) with referenced figures;
- an ISIC 2024 final-project campaign, report package, and presentation notes;
- validation scripts for notebook structure and top-to-bottom execution.

## Delivered learning path

| Week | Topic | Implementation | Research companion |
|---:|---|---|---|
| 1 | Optimization foundations | `ECE567_Module1_Extended_Study_Notes.ipynb` | `week_01_optimization_foundations.md` |
| 2 | Gradient descent | `ECE567_Module2_Extended_Study_Notes.ipynb` | `week_02_gradient_descent.md` |
| 3 | SGD and mini-batches | `ECE567_Module3_Extended_Study_Notes.ipynb` | `week_03_stochastic_gradient_descent.md` |
| 4 | Momentum and Nesterov | `ECE567_Module4_Extended_Study_Notes.ipynb` | `week_04_momentum_nesterov.md` |
| 5 | AdaGrad, RMSProp, Adam, AdamW | `week_05_adaptive_optimizers.ipynb` | `week_05_adaptive_optimizers.md` |
| 6 | AdamW and training strategy | `week_06_adamw_training_strategies.ipynb` | `week_06_adamw_training_strategies.md` |
| 7 | CNN optimization | `week_07_cnn_optimization.ipynb` | `week_07_cnn_optimization.md` |
| 8 | Sequence optimization | `week_08_sequence_optimization.ipynb` | `week_08_sequence_optimization.md` |
| 9 | Generative optimization | `week_09_generative_optimization.ipynb` | `week_09_generative_optimization.md` |

Implementations live under `weekly_implementations/`; reviews under
`literature_reviews/`. See [the course map](docs/course_map.md) for instructor
filename provenance and the syllabus vs delivered-module divergence.

## Repository structure

```text
Applied_ML_Op/
├── instructor_materials/           # Modules 1–9, syllabus, intro PDF, study guide
├── weekly_implementations/         # Extended Weeks 1–4 and curated Weeks 5–9
├── literature_reviews/             # Weekly reviews, frontier bridge, reading crosswalk
├── homeworks/                      # HW2 / HW5 / HW7 and referenced figures
│   └── hw5_adaptive_methods/       # HW5 rebuild notebook, builder, cached results
├── final_project/                  # ISIC 2024 notebooks, report PDF, talk notes
│   └── final_submission_package/   # LaTeX paper, figures, packaged notebooks
├── docs/                           # Course map and curation/audit notes
├── scripts/                        # Guide builder, validate, curated executors
├── requirements.txt
└── README.md
```

Folder indexes:

- [instructor_materials/README.md](instructor_materials/README.md)
- [weekly_implementations/README.md](weekly_implementations/README.md)
- [literature_reviews/README.md](literature_reviews/README.md)
- [homeworks/README.md](homeworks/README.md)
- [final_project/README.md](final_project/README.md)
- [docs/course_map.md](docs/course_map.md) · [docs/repository_curation_notes.md](docs/repository_curation_notes.md)

Instructor filenames and non-identical duplicates are retained as provenance;
new curated files follow `week_nn_topic` naming.

## Quick start

Python 3.11–3.13 is recommended for broad scientific-package compatibility.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

The curated Weeks 5–9 do not download data and are designed to run on CPU.

## Validate the guide

```bash
python scripts/validate_repository.py
python scripts/execute_curated_notebooks.py
```

The first command checks notebook JSON, code syntax, required sections, literature
reviews, and folder indexes. The second executes every curated Week 5–9 code cell
in order in an isolated Python process.

`scripts/build_course_guide.py` is the source-of-truth generator for the curated
notebooks, reviews, indexes, and validation utilities. Edit the generator before
regenerating those files.

## Research and reproducibility standards

1. State the objective, assumptions, and evaluation metric before comparing methods.
2. Match initialization, data order, optimizer steps, tuning budget, and compute.
3. Separate training loss, held-out performance, parameter behavior, and runtime.
4. Report repeated seeds with center and dispersion; do not select on the test set.
5. Label publication status and prefer official proceedings or journal sources.
6. Treat a small notebook experiment as a mechanism test, not a universal ranking.

Raw datasets belong in ignored `data/` directories. Checkpoints and generated
experiment outputs should remain outside the course-source path unless they are
small, documented evidence required by a notebook.

## Important provenance note

The formal syllabus names convex optimization, constrained optimization, nonconvex
optimization, and regularized regression after the adaptive-method modules. The
available delivered notebooks instead continue with AdamW strategy, CNNs,
sequences, and generative models. Both records are preserved in the
[course map](docs/course_map.md); future convex/constrained materials should be
added as explicitly labeled extensions.

## Homeworks

Assignment work is kept separate from the curated weekly guide:

- `homeworks/ECE567_HW2_Momentum.ipynb`
- `homeworks/ECE567_HW5_Erol_Kuluslu.ipynb` and `homeworks/hw5_adaptive_methods/`
- `homeworks/ECE567_HW7_Solution_Problems_2_5.ipynb`

See the [homework index](homeworks/README.md) for figure/output policy.

## Final project

The final study investigates representation-maturity-dependent optimizer behavior
for multimodal, imbalanced ISIC 2024 classification. Artifacts include the
integrated analysis notebook, campaign notebooks NB1–NB4, the written report PDF,
presentation notes, and
[`final_project/final_submission_package/`](final_project/final_submission_package/README.md)
(LaTeX source, figures, packaged notebooks, supporting notes).

Start with the [final-project index](final_project/README.md) and the
[multimodal optimizer-dynamics review](literature_reviews/frontier_multimodal_optimizer_dynamics.md).
These notebooks are data- and compute-dependent and are outside the lightweight
Weeks 5–9 validation suite.

## Scope

This is an academic guide and research workspace, not a claim that one optimizer
is universally best. Results are conditional on data, model, representation,
regularization, schedule, tuning budget, evaluation design, and random variation.
