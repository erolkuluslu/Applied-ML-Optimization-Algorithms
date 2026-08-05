# ECE 567 Final Report Package

This package contains the final LaTeX report, compiled PDF preview, supporting explanatory notes, and the notebooks used in the project.

## Main paper

- `paper/main.tex` - IEEE-style LaTeX source.
- `paper/ECE567_Erol_Kuluslu_Full_Ready_Report.pdf` - compiled preview PDF.
- `paper/figures/` - all figures used by the LaTeX file.
- `paper/references.bib` - cleaned bibliography file for reference management. The compiled paper uses an embedded IEEE `thebibliography` block to avoid BibTeX formatting failures.

## Notebooks

- `notebooks/00_original_optimizer_dynamics_isic2024_erol_kuluslu.ipynb` - original optimizer-dynamics notebook with the first branch-diagnostic observation.
- `notebooks/NB1_ISIC_FromScratch_Control_OptimizerStudy.ipynb` - from-scratch CNN late-fusion control.
- `notebooks/NB2_ISIC_Pretrained_PartialFinetune_OptimizerStudy.ipynb` - pretrained ResNet18 partial-fine-tuning optimizer study.
- `notebooks/NB3_ISIC_GBDT_Metadata_Stacking_Kaggle.ipynb` - full-metadata GBDT ensemble and Kaggle submission pipeline.
- `notebooks/NB4_ISIC_IntermediateFusion_OptimizerStudy_OPTIONAL.ipynb` - intermediate-fusion ablation.
- `notebooks/Kaggle_Metadata_GBDT_Submission_Notebook.ipynb` - Kaggle-ready metadata GBDT notebook.
- `notebooks/Kaggle_Submit_Precomputed_Colab_Result.ipynb` - notebook for submitting a precomputed Colab CSV.

## How to compile the paper

From inside the `paper/` directory, run:

```bash
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The output file will be `main.pdf`.

## Supporting notes

- `supporting/PROJECT_JOURNEY_NOTES.md` - concise explanation of how the project developed from the first notebook to the full nested-scale study. This is not written as part of the journal paper; it is a personal/explanatory document.
- `supporting/NOTEBOOK_MAP_AND_RESULTS.md` - notebook-by-notebook explanation and results table.
- `supporting/JOURNAL_REVISION_TODO.md` - short list of what still needs to be done for journal submission.
