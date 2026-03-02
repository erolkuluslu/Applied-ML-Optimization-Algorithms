# Applied Machine Learning Optimization Algorithms

## Repository Overview

This repository is the official academic and technical workspace for my graduate course:

- **Course:** ECE 567 - Foundations of Optimization for Machine Learning
- **Instructor:** Dr. Khaled Hejja
- **Institution:** Abdullah Gul University (AGU)
- **Term:** Spring 2026 (2025–2026 Academic Year)


The project is designed as a complete, semester-long record of rigorous learning, implementation, and research production. It combines mathematical depth, reproducible coding practice, critical reading, and publication-oriented writing.

## Core Intention

This repository exists to demonstrate depth of competence in machine learning optimization beyond high-level framework usage.

As an AI Specialist conducting R&D, I use this repository to prove practical and theoretical mastery by:

- implementing optimization algorithms from scratch using **Python + NumPy**;
- deriving and validating update rules from calculus and linear algebra foundations;
- analyzing optimizer behavior through experiments, convergence diagnostics, and hyperparameter studies;
- translating weekly technical progress into high-quality academic outputs.

In short, this is a deliberate effort to transform graduate coursework into a visible, research-grade portfolio that operates at the intersection of:

- rigorous academic understanding,
- reproducible software engineering,
- and public technical communication.

## Why This Repository Matters

This repository serves five concrete goals:

1. **Technical Credibility**
   Show clear evidence of implementing and understanding optimization internals, not only calling `.fit()` or high-level trainer APIs.

2. **Research Maturity**
   Build a continuous pipeline from weekly study to literature synthesis and final paper drafting.

3. **Public Accountability**
   Maintain a weekly update cadence to enforce disciplined progress.

4. **Professional Visibility**
   Build in public to make high-quality, graduate-level work visible to peers, recruiters, and researchers.

5. **Long-Term Reuse**
   Preserve clean, reusable implementations and conceptual notes for future research and production work.

## Scope of This Repository

The scope follows the course trajectory and includes both theory and implementation. The work covers:

- optimization foundations and mathematical preliminaries (gradients, Hessians, Taylor expansions, convexity basics);
- first-order methods (Batch Gradient Descent, SGD, Mini-batch GD);
- acceleration methods (Momentum, Nesterov);
- adaptive methods (AdaGrad, RMSprop, Adam, AdamW);
- convex and constrained optimization formulations, including CVXPY and SciPy workflows where relevant;
- non-convex optimization challenges (local minima, saddle points, initialization effects, practical heuristics);
- regularization as optimization (L1 and L2 viewpoints and constrained formulations);
- applied model training studies (for example linear/logistic models and neural-network training setups);
- optimizer benchmarking and hyperparameter sensitivity analyses;
- weekly literature reviews of foundational and influential optimization papers;
- final-project integration and publication-oriented writing.

## Repository Structure

```text
Applied_ML_Op/
├── instructor_materials/     # Instructor-provided notebooks and course documents
├── weekly_implementations/   # Weekly algorithm implementations and experiments
├── literature_reviews/       # Structured reading notes and paper syntheses
├── final_project/            # Integrated project artifacts and final paper materials
├── .gitignore                # Python/Jupyter/environment and large-file ignore rules
└── README.md                 # Project charter, scope, and workflow
```

## Working Methodology

This repository is intentionally built piece by piece every week.

### Weekly Workflow

1. Study current module materials from `instructor_materials/`.
2. Re-derive and implement core optimization logic in `weekly_implementations/`.
3. Run experiments, compare optimizer behavior, and document findings.
4. Produce or update paper reviews in `literature_reviews/`.
5. Consolidate reusable results toward `final_project/`.
6. Publish incremental updates to maintain accountability and transparent progress.

### Engineering and Research Standards

- prioritize from-scratch implementations before relying on high-level libraries;
- keep experiments reproducible and clearly documented;
- separate derivation, implementation, and analysis clearly;
- write concise but technically precise notes suitable for later paper integration;
- treat this repository as a research laboratory and a professional portfolio simultaneously.

## Mapping to Course Direction

Based on the current instructor materials and syllabus, this repository is aligned with the progression from:

- foundational optimization mathematics,
- Gradient Descent theory and implementation,
- stochastic and momentum-based methods,
- adaptive optimizers,
- convex and constrained optimization,
- non-convex deep-learning optimization,
- and applied studies in computer vision and NLP optimization settings.

## Current Status and Growth Plan

The repository is in active development throughout the semester.
Each module contributes new artifacts, and all weekly outputs are designed to accumulate into a high-quality, publication-ready final research paper.

## Intended Audience

This repository is useful for:

- researchers and graduate students interested in optimizer internals;
- engineers who want practical, transparent optimization implementations;
- recruiters and technical evaluators seeking evidence of deep ML foundations;
- practitioners who value rigorous theory-to-code traceability.
