# Week 06 literature review — AdamW and professional training strategies

    ## Scope and notebook alignment

    This review supports the delivered Module 6 notebook and the corresponding
    weekly implementation. Its scope is **decoupled decay, schedules, range tests, search design, scaling, repeated seeds**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*](https://openreview.net/forum?id=Bkg6RiCqY7) | ICLR 2019 · peer-reviewed | Shows why L2 regularization and weight decay diverge for adaptive methods and proposes AdamW. |
| [Loshchilov and Hutter (2017), *SGDR: Stochastic Gradient Descent with Warm Restarts*](https://openreview.net/forum?id=Skq89Scxx) | ICLR 2017 · peer-reviewed | Introduces cosine annealing with restarts as an anytime training policy. |
| [Bergstra and Bengio (2012), *Random Search for Hyper-Parameter Optimization*](https://www.jmlr.org/papers/v13/bergstra12a.html) | JMLR · peer-reviewed | Explains why random search can dominate grids when only a few dimensions matter. |
| [Defazio et al. (2024), *The Road Less Scheduled*](https://papers.nips.cc/paper_files/paper/2024/hash/136b9a13861308c8948cd308ccd02658-Abstract-Conference.html) | NeurIPS 2024 · peer-reviewed | Challenges the assumption that learning-rate scheduling must be external to the optimizer. |
| [Wang and Aitchison (2025), *How to Set AdamW's Weight Decay as You Scale Model and Dataset Size*](https://openreview.net/forum?id=IszVnczhfz) | ICML 2025 · peer-reviewed | Derives an EMA-timescale view and empirical scaling rules for AdamW decay. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Wang and Aitchison (2025), *How to Set AdamW's Weight Decay as You Scale Model and Dataset Size*** is included as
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

    **Module-specific caution:** Hyperparameter selection must not repeatedly inspect the final test set; report the complete training policy.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 06 notebook.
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
