# Week 07 literature review — CNN optimization

    ## Scope and notebook alignment

    This review supports the delivered Module 7 notebook and the corresponding
    weekly implementation. Its scope is **residual paths, normalization, augmentation, smoothing, sharpness, modern ConvNets**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Ioffe and Szegedy (2015), *Batch Normalization*](https://proceedings.mlr.press/v37/ioffe15.html) | ICML 2015 · peer-reviewed | Introduces batch-dependent normalization and demonstrates easier optimization of deep networks. |
| [He et al. (2016), *Deep Residual Learning for Image Recognition*](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) | CVPR 2016 · peer-reviewed | Makes very deep convolutional networks trainable using residual pathways. |
| [Müller, Kornblith, and Hinton (2019), *When Does Label Smoothing Help?*](https://proceedings.neurips.cc/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html) | NeurIPS 2019 · peer-reviewed | Studies calibration, representation geometry, and distillation trade-offs of label smoothing. |
| [Foret et al. (2021), *Sharpness-Aware Minimization*](https://openreview.net/forum?id=6Tm1mposlrM) | ICLR 2021 · peer-reviewed | Optimizes loss in a local neighborhood to target low loss and low sharpness. |
| [Liu et al. (2022), *A ConvNet for the 2020s*](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html) | CVPR 2022 · peer-reviewed | Shows how modern training and design choices alter conclusions about ConvNet capability. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Ioffe and Szegedy (2015), *Batch Normalization*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Liu et al. (2022), *A ConvNet for the 2020s*** is included as
    the most modern item in this focused set; its publication status is shown in the
    table so novelty is not mistaken for settled evidence.

    The implementation notebook deliberately uses small controlled problems. These
    are mechanism tests: they answer whether an update behaves as the equations
    predict under known conditions. They do not establish dominance on large models.
    A defensible empirical claim requires matched data order, initialization, update
    count, tuning budget, and evaluation protocol, followed by repeated seeds.

    ## Critical reading lens

    - **Optimization target:** Is the paper minimizing empirical risk, a regularized
      objective, a neighborhood loss, a variational bound, or a game?
    - **Assumptions:** Which smoothness, convexity, bounded-variance, stationarity, or
      scale assumptions are required?
    - **Comparison budget:** Were baselines tuned comparably and trained for the same
      examples, updates, tokens, or wall-clock time?
    - **Evidence:** Are results theoretical, mechanistic, benchmark-scale, or all
      three? Does the evidence support the breadth of the claim?
    - **Reproducibility:** Are seeds, schedules, parameter exclusions, preprocessing,
      and evaluation checkpoints reported?

    **Module-specific caution:** Architecture and training recipe are coupled. Attribute gains through controlled ablations and equal compute.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 07 notebook.
    2. Form a falsifiable hypothesis before changing a hyperparameter.
    3. Add one ablation that isolates the proposed mechanism.
    4. Repeat the comparison across seeds and report center plus dispersion.
    5. Record a limitation that prevents generalizing beyond the experiment.

    ## Suggested reading order

    Start with the first paper for terminology and problem framing. Read the middle
    papers to understand failure cases and practical refinements. Finish with the
    newest peer-reviewed paper or clearly labeled preprint, then write a one-paragraph
    comparison answering: *what became possible, what assumption changed, and what
    remains unresolved?*

    ## Citation policy

    Links point to primary or official sources. Downloaded PDFs are intentionally not
    committed because publisher licenses and repository size vary; use the linked
    official PDF buttons for personal study. Verify venue status and version date
    before citing frontier work in a manuscript.
