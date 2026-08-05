# Frontier review — optimizer dynamics in imbalanced multimodal learning

## Why this belongs in the guide

The final project studies optimizer behavior across representation maturity and
fusion settings on ISIC 2024. The closest research thread is not merely “Adam
versus SGD”; it is the interaction among modality competition, gradient conflict,
pretraining, fusion, imbalance, and optimizer policy. Conclusions therefore need
factorial evidence rather than a universal optimizer ranking.

## Primary reading set

| Paper | Status | Relevance |
|---|---|---|
| [Huang et al. (2022), *Modality Competition: What Makes Joint Training of Multi-modal Network Fail?*](https://proceedings.mlr.press/v162/huang22e.html) | ICML 2022 · peer-reviewed | Gives a theoretical account of losing modalities under joint late-fusion training. |
| [Fan et al. (2023), *PMR: Prototypical Modal Rebalance for Multimodal Learning*](https://openaccess.thecvf.com/content/CVPR2023/html/Fan_PMR_Prototypical_Modal_Rebalance_for_Multimodal_Learning_CVPR_2023_paper.html) | CVPR 2023 · peer-reviewed | Intervenes on the slow-learning modality using prototypes and early entropy regularization. |
| [Wei et al. (2024), *Enhancing Multimodal Cooperation via Sample-level Modality Valuation*](https://openaccess.thecvf.com/content/CVPR2024/html/Wei_Enhancing_Multimodal_Cooperation_via_Sample-level_Modality_Valuation_CVPR_2024_paper.html) | CVPR 2024 · peer-reviewed | Moves from global modality weighting to sample-level valuation. |
| [Wei and Hu (2024), *MMPareto*](https://proceedings.mlr.press/v235/wei24d.html) | ICML 2024 · peer-reviewed | Addresses gradient conflict between multimodal and auxiliary unimodal objectives using Pareto integration. |
| [Guo et al. (2024), *Classifier-guided Gradient Modulation*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f0c68d99827dc09ed28aa073455efcbe-Abstract-Conference.html) | NeurIPS 2024 · peer-reviewed | Modulates both gradient magnitude and direction while remaining less tied to one optimizer or modality count. |
| [Yang et al. (2024), *Facilitating Multimodal Classification via Dynamically Learning Modality Gap*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/71b17f00017da0d73823ccf7fbce2d4f-Abstract-Conference.html) | NeurIPS 2024 · peer-reviewed | Frames differing label-fitting difficulty and convergence speed as a source of modality imbalance. |

## Synthesis for the final project

The papers converge on one warning: a uniform joint objective does not imply
uniform learning progress. A high-capacity, pretrained, or lower-noise branch can
dominate the shared prediction while the weaker branch receives less useful
optimization signal. Gradient magnitude is only part of the story; direction,
conflict with auxiliary objectives, per-sample usefulness, and representation
maturity also matter.

This supports a **representation-maturity-dependent** hypothesis: from-scratch
encoders may benefit from policies that stabilize noisy and imbalanced gradients,
whereas pretrained encoders can make the optimizer comparison less important than
decay, fine-tuning depth, fusion, and learning-rate policy. That is a hypothesis
consistent with the literature and project observations—not a universal law.

## Stronger experimental design

Use a factorial table with at least:

- representation: from scratch / pretrained frozen / partially fine-tuned;
- fusion: image only / metadata only / late / intermediate;
- optimizer policy: SGD-momentum / Adam / AdamW, each tuned fairly;
- imbalance intervention: none / sampler or loss weighting;
- seed: at least three, preferably five.

For every run log validation pAUC, AP, ROC-AUC, gradient norms per branch,
update-to-weight ratios, branch-specific probe performance, modality ablations,
learning rate, and parameter norm. Compare equal optimizer steps and a
wall-clock-matched view. Keep the final test set sealed until selection is complete.

## Claims that the evidence can and cannot support

The project can support conditional statements such as “under this representation,
fusion, search budget, and data split, policy A had higher mean pAUC.” It cannot
support “AdamW is the best multimodal optimizer” without broader datasets, tasks,
architectures, tuning budgets, and uncertainty analysis.

## Fresh-work policy

The main list stops at peer-reviewed 2024 work because it is the strongest direct
match found in authoritative proceedings. New 2025–2026 submissions may be useful
for horizon scanning, but should be kept in a clearly labeled watchlist until venue
decisions and revised versions are stable.
