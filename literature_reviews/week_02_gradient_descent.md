# Week 02 literature review — Gradient descent and learning-rate selection

    ## Scope and notebook alignment

    This review supports the delivered Module 2 notebook and the corresponding
    weekly implementation. Its scope is **smoothness, convergence rates, line search, finite-difference verification**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Bottou, Curtis, and Nocedal (2018), *Optimization Methods for Large-Scale Machine Learning*](https://epubs.siam.org/doi/10.1137/16M1080173) | SIAM Review · peer-reviewed survey | A rigorous bridge between deterministic and stochastic first-order optimization. |
| [Armijo (1966), *Minimization of Functions Having Lipschitz Continuous First Partial Derivatives*](https://projecteuclid.org/journals/pacific-journal-of-mathematics/volume-16/issue-1/Minimization-of-functions-having-Lipschitz-continuous-first-partial-derivatives/pjm/1102995080.full) | Pacific Journal of Mathematics · peer-reviewed | Provides the sufficient-decrease principle behind backtracking line search. |
| [Nesterov (1983), *A Method for Solving the Convex Programming Problem with Convergence Rate O(1/k²)*](https://www.mathnet.ru/eng/dan46009) | Seminal conference paper | Establishes the accelerated first-order rate that motivates later momentum methods. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Bottou, Curtis, and Nocedal (2018), *Optimization Methods for Large-Scale Machine Learning*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Nesterov (1983), *A Method for Solving the Convex Programming Problem with Convergence Rate O(1/k²)*** is included as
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

    **Module-specific caution:** Classical rates require assumptions that deep-network training often violates; state the regime before applying a theorem.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 02 notebook.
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
