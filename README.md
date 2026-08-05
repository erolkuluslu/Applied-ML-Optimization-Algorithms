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

- mathematical derivations connected to executable experiments;
- from-scratch implementations of first-order, momentum, and adaptive methods;
- CPU-safe Weeks 5–9 that complete the delivered instructor-notebook sequence;
- nine literature reviews based on primary and official research sources;
- an explicit distinction between peer-reviewed work and frontier preprints;
- a final-project reading guide for imbalanced multimodal optimization;
- validation scripts for notebook structure and top-to-bottom execution.

## Delivered learning path

| Week | Topic | Implementation | Research companion |
|---:|---|---|---|
| 1 | Optimization foundations | existing extended notebook | foundational geometry and loss landscapes |
| 2 | Gradient descent | existing extended notebook | smoothness, convergence, and line search |
| 3 | SGD and mini-batches | existing extended notebook | gradient noise, batch size, and generalization |
| 4 | Momentum and Nesterov | existing extended notebook | acceleration, damping, and modern momentum |
| 5 | AdaGrad, RMSProp, Adam, AdamW | curated offline notebook | adaptive preconditioning and failure cases |
| 6 | AdamW and training strategy | curated offline notebook | decay, schedules, search, and scaling |
| 7 | CNN optimization | curated digits notebook | residuals, normalization, regularization, SAM |
| 8 | Sequence optimization | curated synthetic notebook | clipping, warmup, pre-norm, attention efficiency |
| 9 | Generative optimization | curated digits/2-D notebook | VAE, GAN, diffusion, flow matching |

See [the course map](docs/course_map.md) for exact filenames and the documented
divergence between the formal syllabus and the delivered Modules 6–9.

## Repository structure

```text
Applied_ML_Op/
├── instructor_materials/      # Original notebooks and course documents
├── weekly_implementations/    # Extended Weeks 1–4 and curated Weeks 5–9
├── literature_reviews/        # Nine reviews and the final-project frontier review
├── homeworks/                 # Assignment notebooks and referenced figures
├── final_project/             # ISIC 2024 optimizer-dynamics study
├── docs/                      # Course map and curation/audit notes
├── scripts/                   # Deterministic build and validation utilities
├── requirements.txt
└── README.md
```

Each major folder has its own index. Instructor filenames and non-identical
duplicates are retained as provenance; new curated files follow
`week_nn_topic` naming.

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

## Final project

The final study investigates representation-maturity-dependent optimizer behavior
for multimodal, imbalanced ISIC 2024 classification. Start with the
[final-project index](final_project/README.md) and the
[multimodal optimizer-dynamics review](literature_reviews/frontier_multimodal_optimizer_dynamics.md).

## Scope

This is an academic guide and research workspace, not a claim that one optimizer
is universally best. Results are conditional on data, model, representation,
regularization, schedule, tuning budget, evaluation design, and random variation.
