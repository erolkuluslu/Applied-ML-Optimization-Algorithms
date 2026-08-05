# Instructor materials index

This directory is a provenance-preserving source archive. Filenames are left as
provided even when punctuation, spaces, or duplicate suffixes are inconsistent.
Use the clean module labels below when citing or linking them elsewhere.

| Module | Canonical label | Notes |
|---:|---|---|
| 0 | Course introduction and setup | PDF |
| — | Graduate course syllabus | PDF; formal plan differs from delivered Modules 6–9 |
| — | Complete study guide | DOCX covering the delivered nine-module sequence |
| 1 | Optimization foundations | notebook |
| 2 | Gradient descent | notebook |
| 3 | SGD and mini-batch gradient descent | two versions; `(1)` contains a different/expanded executed state |
| 4 | Momentum and Nesterov acceleration | notebook |
| 5 | AdaGrad, RMSProp, Adam, AdamW | two versions with non-identical cells/outputs |
| 6 | Adam vs AdamW and professional strategies | contains saved output errors in optional Plotly/result-key cells; source is preserved |
| 7 | CNN optimization | notebook |
| 8 | Sequence optimization | notebook |
| 9 | Generative-model optimization | notebook |

## Data policy

Large downloaded datasets belong in `instructor_materials/data/` and are ignored
by Git. Do not delete an instructor notebook merely because a duplicate exists:
compare cell source and outputs first. Curated implementations avoid network
downloads so core validation does not depend on this data directory.
