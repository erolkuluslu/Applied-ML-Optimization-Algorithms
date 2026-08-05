# Week 03 literature review — Stochastic and mini-batch gradient descent

    ## Scope and notebook alignment

    This review supports the delivered Module 3 notebook and the corresponding
    weekly implementation. Its scope is **gradient estimators, variance, batch size, generalization, compute efficiency**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Keskar et al. (2017), *On Large-Batch Training for Deep Learning*](https://openreview.net/forum?id=H1oyRlYgg) | ICLR 2017 · peer-reviewed | Links large-batch training, sharp solutions, and a generalization gap in controlled experiments. |
| [Smith, Elsen, and De (2020), *On the Generalization Benefit of Noise in SGD*](https://proceedings.mlr.press/v119/smith20a.html) | ICML 2020 · peer-reviewed | Separates effects of stochastic noise from other batch-size-dependent changes. |
| [Sclocchi et al. (2023), *Dissecting the Effects of SGD Noise in Distinct Regimes of Deep Learning*](https://proceedings.mlr.press/v202/sclocchi23a.html) | ICML 2023 · peer-reviewed | Shows that the role of SGD noise depends on training regime and scale. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Keskar et al. (2017), *On Large-Batch Training for Deep Learning*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Sclocchi et al. (2023), *Dissecting the Effects of SGD Noise in Distinct Regimes of Deep Learning*** is included as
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

    **Module-specific caution:** Batch-size claims are confounded by step count, data order, normalization, learning-rate scaling, and hardware throughput.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 03 notebook.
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
