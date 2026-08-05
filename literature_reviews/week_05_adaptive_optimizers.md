# Week 05 literature review — Adaptive learning-rate methods

    ## Scope and notebook alignment

    This review supports the delivered Module 5 notebook and the corresponding
    weekly implementation. Its scope is **coordinate preconditioning, moment estimation, bias correction, convergence, decay**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Duchi, Hazan, and Singer (2011), *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*](https://www.jmlr.org/papers/v12/duchi11a.html) | JMLR · peer-reviewed | Introduces AdaGrad and its geometry-aware regret guarantees. |
| [Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) | ICLR 2015 · peer-reviewed | Combines momentum, adaptive second moments, and initialization-bias correction. |
| [Reddi, Kale, and Kumar (2018), *On the Convergence of Adam and Beyond*](https://openreview.net/forum?id=ryQu7f-RZ) | ICLR 2018 · peer-reviewed | Constructs non-convergence examples and proposes AMSGrad. |
| [Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*](https://openreview.net/forum?id=Bkg6RiCqY7) | ICLR 2019 · peer-reviewed | Explains why coupled L2 regularization and weight decay differ for adaptive methods. |
| [Liu et al. (2019), *On the Variance of the Adaptive Learning Rate and Beyond*](https://arxiv.org/abs/1908.03265) | arXiv 2019 · preprint | Introduces RAdam, the exact frontier optimizer discussed in the instructor notebook; later work disputes whether variance rectification explains warmup. |
| [Vyas et al. (2024), *SOAP: Improving and Stabilizing Shampoo using Adam*](https://arxiv.org/abs/2409.11321) | arXiv 2024 · preprint | Combines matrix preconditioning ideas with Adam-like updates; useful as a frontier reading, not settled consensus. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Duchi, Hazan, and Singer (2011), *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Vyas et al. (2024), *SOAP: Improving and Stabilizing Shampoo using Adam*** is included as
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

    **Module-specific caution:** Fast training loss is not sufficient: compare validation behavior, parameter norms, memory cost, and tuning budget.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 05 notebook.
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
