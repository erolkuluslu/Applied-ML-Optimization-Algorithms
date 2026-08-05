# Week 08 literature review — Sequence optimization

    ## Scope and notebook alignment

    This review supports the delivered Module 8 notebook and the corresponding
    weekly implementation. Its scope is **long credit assignment, clipping, warmup, normalization placement, attention efficiency**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Pascanu, Mikolov, and Bengio (2013), *On the Difficulty of Training Recurrent Neural Networks*](https://proceedings.mlr.press/v28/pascanu13.html) | ICML 2013 · peer-reviewed | Analyzes vanishing/exploding gradients and motivates norm clipping. |
| [Vaswani et al. (2017), *Attention Is All You Need*](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) | NeurIPS 2017 · peer-reviewed | Replaces recurrence with attention and formalizes the warmup/inverse-square-root training recipe. |
| [Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*](https://proceedings.mlr.press/v119/xiong20b.html) | ICML 2020 · peer-reviewed | Explains why pre-norm improves gradient behavior and can reduce warmup dependence. |
| [Dao (2024), *FlashAttention-2*](https://openreview.net/forum?id=mZn2Xyh9Ec) | ICLR 2024 · peer-reviewed | Improves attention efficiency through better work partitioning and memory access. |
| [Kedia et al. (2025), *The Impact of Layer Normalization on Transformer Generalization*](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6f7d90b1198fec96defd80b5ebd5bc81-Abstract-Conference.html) | NeurIPS 2025 · peer-reviewed | Provides a current view of normalization placement and generalization trade-offs. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Pascanu, Mikolov, and Bengio (2013), *On the Difficulty of Training Recurrent Neural Networks*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Kedia et al. (2025), *The Impact of Layer Normalization on Transformer Generalization*** is included as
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

    **Module-specific caution:** Sequence length, token budget, batch construction, and optimizer steps must be controlled when comparing models.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 08 notebook.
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
