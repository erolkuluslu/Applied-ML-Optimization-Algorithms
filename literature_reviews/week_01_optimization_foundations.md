# Week 01 literature review — Optimization foundations and loss geometry

    ## Scope and notebook alignment

    This review supports the delivered Module 1 notebook and the corresponding
    weekly implementation. Its scope is **gradients, Hessians, Taylor models, conditioning, nonconvex critical points**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Dauphin et al. (2014), *Identifying and Attacking the Saddle Point Problem*](https://proceedings.neurips.cc/paper_files/paper/2014/hash/04192426585542c54b96ba14445be996-Abstract.html) | NeurIPS 2014 · peer-reviewed | Argues that high-dimensional nonconvex difficulty is often dominated by saddle points rather than poor local minima. |
| [Li et al. (2018), *Visualizing the Loss Landscape of Neural Nets*](https://proceedings.neurips.cc/paper_files/paper/2018/hash/a41b3bb3e6b050b6c9067c67f663b915-Abstract.html) | NeurIPS 2018 · peer-reviewed | Introduces filter-normalized visualizations and connects architecture choices to landscape geometry. |
| [Cohen et al. (2021), *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*](https://openreview.net/forum?id=jh-rTtvkGeM) | ICLR 2021 · peer-reviewed | Shows that practical training can operate beyond the classical local stability threshold. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Dauphin et al. (2014), *Identifying and Attacking the Saddle Point Problem*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Cohen et al. (2021), *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*** is included as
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

    **Module-specific caution:** Use low-dimensional visualizations as diagnostics, not evidence that a full neural objective has the same geometry.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 01 notebook.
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
