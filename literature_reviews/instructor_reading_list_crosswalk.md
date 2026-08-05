# Instructor reading-list crosswalk and critical review

## Purpose

Several instructor notebooks end with “top papers” lists. Those lists are useful
historical anchors, but they repeat across modules and sometimes place a paper
under the week in which it was mentioned rather than the topic it most directly
supports. This crosswalk preserves every explicit end-list recommendation, routes
it to the strongest review in this repository, and adds a critical note.

## Module 1 list

| Instructor recommendation | Best home in this guide | Critical review |
|---|---|---|
| [Adam](https://arxiv.org/abs/1412.6980) | Week 05 | Essential for bias correction and moment adaptation, but the original convergence argument does not settle later non-convergence counterexamples. |
| [ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) | Week 07 | A landmark demonstration that parameterization changes trainability; it is an architecture paper with optimization consequences. |
| [Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.html) | Week 07 | Empirically decisive, but “internal covariate shift” is not a complete modern explanation of its benefit. |
| [Dropout](https://www.jmlr.org/papers/v15/srivastava14a.html) | Week 07 extension | Foundational regularization work; compare it with augmentation and explicit decay under equal compute. |
| [AdaGrad](https://www.jmlr.org/papers/v12/duchi11a.html) | Week 05 | Foundational adaptive geometry with strong sparse/online motivation; its monotonically growing accumulator can make late updates too small. |

**Assessment.** These are excellent field-level papers, but only AdaGrad directly
belongs to a foundations-to-optimizer thread. The Week 01 review therefore adds
loss geometry, saddle points, landscape visualization, and edge-of-stability work
that more directly answers the module's stated questions.

## Module 2 list

The explicit list repeats AdaGrad, Adam, Sutskever et al. on momentum, and Batch
Normalization, and cites [Hinton's RMSProp lecture
slides](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf).
The lecture slides are the standard historical source because RMSProp was not
introduced in a conventional paper. This makes it important provenance, but it
should not be described as a peer-reviewed optimizer paper.

For basic gradient descent, the curated Week 02 reading instead foregrounds
Armijo sufficient decrease, large-scale first-order optimization, and Nesterov
acceleration. Those sources are better aligned to step-size choice, convergence
assumptions, and the limitations of full-batch updates.

## Module 3 list

The end list again names Adam, AdaGrad, Sutskever et al., RMSProp, and
[Keskar et al. (2017)](https://openreview.net/forum?id=H1oyRlYgg). Keskar is the
most direct match to the module and is retained in Week 03. Its sharp-versus-flat
interpretation is influential, but sharpness is parameterization-sensitive and
batch-size comparisons can be confounded by learning-rate scaling, update count,
normalization, and compute. The curated review therefore adds controlled work on
SGD noise by Smith et al. (2020) and regime-dependent analysis by Sclocchi et al.
(2023).

## Module 4 list

The notebook recommends Nesterov (1983), Rumelhart–Hinton–Williams (1986),
Sutskever et al. (2013), Adam, and AlexNet, then solves a research exercise on
[Lookahead](https://proceedings.neurips.cc/paper/2019/hash/90fd4f88f588ae64038134f1eeaa023f-Abstract.html).

- Nesterov supplies the convex acceleration theorem; it should not be used as a
  blanket guarantee for nonconvex neural training.
- the backpropagation and
  [AlexNet](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
  papers are historical evidence that momentum participates in successful systems,
  not controlled momentum ablations;
- Sutskever et al. is the strongest direct deep-learning study in the list;
- Lookahead is a relevant meta-optimizer, but its theoretical analysis is limited
  and it should be compared with averaging baselines under a matched budget;
- Lion is added as a modern sign-and-momentum direction rather than presented as a
  drop-in universal improvement.

## Module 5 list

The notebook names Adam, AdaGrad, Hinton's RMSProp lecture, Sutskever et al., and
[AdamW](https://openreview.net/forum?id=Bkg6RiCqY7). Its research exercise reviews
[RAdam](https://arxiv.org/abs/1908.03265).

AdamW is the most important missing conceptual distinction in many introductory
lists: adding L2 to an Adam gradient is not the same update as decoupled shrinkage.
RAdam is useful frontier reading because it proposes early adaptive-rate variance
as the warmup problem. It must be read beside
[Ma and Yarats (2019)](https://arxiv.org/abs/1910.04209), which argues that update
magnitude is the more relevant mechanism and finds simple untuned warmup
competitive. This disagreement is an exemplary critical-reading exercise.

## Modules 6–8

These notebooks do not end with a comparable formal paper list. Their research
claims are therefore anchored to primary sources in the curated reviews:

- Week 06: AdamW, SGDR, random search, schedule-free optimization, and 2025
  weight-decay scaling;
- Week 07: BatchNorm, ResNet, label smoothing, SAM, and ConvNeXt;
- Week 08: recurrent-gradient pathology, the Transformer, pre-norm analysis,
  FlashAttention-2, and 2025 normalization research.

This is especially important for broad claims about Transformers or intelligence:
the optimization evidence supports statements about gradient flow, parallelism,
memory cost, and training stability—not categorical claims about reasoning or AGI.

## Module 9 list

The exact end list names
[Hinton and Salakhutdinov (2006)](https://www.science.org/doi/10.1126/science.1127647),
[Kingma and Welling](https://arxiv.org/abs/1312.6114), and
[Goodfellow et al.](https://proceedings.neurips.cc/paper_files/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html).
All three are retained. The curated Week 09 review extends the sequence through
Wasserstein GAN, diffusion, flow matching, and peer-reviewed 2025 work on
hyperparameter transfer for diffusion Transformers.

## Recommended use

Read the instructor list for historical orientation, then use the corresponding
weekly review to test assumptions, inspect contrary evidence, and connect the paper
to a bounded experiment. A paper is “top class” because of venue, evidence,
influence, or conceptual importance—not because a notebook labels it that way.
