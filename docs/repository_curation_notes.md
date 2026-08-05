# Repository curation notes

## What was inspected

- root documentation, dependency declaration, ignore rules, and Git state;
- every notebook in `instructor_materials/`, `weekly_implementations/`,
  `homeworks/`, and `final_project/`;
- the course-introduction PDF, formal syllabus PDF, complete DOCX study guide,
  and final-project PDF;
- notebook cell counts, code/markdown balance, execution state, saved errors,
  syntax parseability, and duplicate source hashes.

## Findings addressed by this guide

1. The instructor sequence has nine modules, but implementations stopped after
   Module 4. Curated, offline Weeks 5–9 now close that gap.
2. The formal syllabus and delivered modules diverge after Module 5. The course
   map preserves both without relabeling history.
3. `literature_reviews/` was empty. It now contains nine primary-source reading
   guides and a final-project frontier review.
4. Instructor and legacy filenames are inconsistent. They are indexed under clean
   canonical labels rather than destructively renamed.
5. Raw CIFAR data and generated artifacts were mixed with source. Ignore rules and
   folder policies now distinguish source, data, outputs, and checkpoints.
6. Duplicate Module 3 and Module 5 instructor notebooks are not byte-equivalent.
   They remain intact and are explicitly documented.

## Known source-material issues intentionally preserved

- Module 6 contains saved errors in optional visualization/result lookup cells.
- Some instructor cells contain notebook magics or prose-like code that a plain
  Python parser cannot validate.
- Several student/final-project notebooks require external datasets, Kaggle paths,
  or accelerators and are outside the lightweight execution suite.

These facts are provenance notes, not permission to rewrite instructor or submitted
work. Corrections should be made in a separately named annotated copy.
