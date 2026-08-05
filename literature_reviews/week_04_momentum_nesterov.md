# Week 04 literature review — Momentum and Nesterov acceleration

    ## Scope and notebook alignment

    This review supports the delivered Module 4 notebook and the corresponding
    weekly implementation. Its scope is **heavy-ball dynamics, look-ahead gradients, damping, initialization**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Nesterov (1983), *A Method for Solving a Convex Programming Problem with Convergence Rate O(1/k²)*](https://doi.org/10.1016/0041-5553(83)90139-3) | Seminal conference paper | Introduces accelerated gradient descent and its optimal first-order rate for smooth convex optimization. |
| [Sutskever et al. (2013), *On the Importance of Initialization and Momentum in Deep Learning*](https://proceedings.mlr.press/v28/sutskever13.html) | ICML 2013 · peer-reviewed | Demonstrates that momentum and initialization can make previously difficult deep-network objectives trainable. |
| [Goh (2017), *Why Momentum Really Works*](https://distill.pub/2017/momentum/) | Distill · peer-reviewed exposition | Builds geometric intuition for momentum on ravines and ill-conditioned objectives. |
| [Zhang et al. (2019), *Lookahead Optimizer: k Steps Forward, 1 Step Back*](https://proceedings.neurips.cc/paper/2019/hash/90fd4f88f588ae64038134f1eeaa023f-Abstract.html) | NeurIPS 2019 · peer-reviewed | Separates fast inner updates from interpolated slow weights; a direct match to the module's research exercise. |
| [Chen et al. (2023), *Symbolic Discovery of Optimization Algorithms* (Lion)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a39b4925e35cf447ccba8757137d84f-Abstract.html) | NeurIPS 2023 · peer-reviewed | Uses program search to discover a sign-and-momentum optimizer and reopens questions about optimizer design. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Nesterov (1983), *A Method for Solving a Convex Programming Problem with Convergence Rate O(1/k²)*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Chen et al. (2023), *Symbolic Discovery of Optimization Algorithms* (Lion)** is included as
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

    **Module-specific caution:** Acceleration guarantees for convex objectives do not directly predict every deep-network outcome.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 04 notebook.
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
