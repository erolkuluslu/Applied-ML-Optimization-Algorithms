# Week 09 literature review — Generative-model optimization

    ## Scope and notebook alignment

    This review supports the delivered Module 9 notebook and the corresponding
    weekly implementation. Its scope is **reconstruction, variational bounds, adversarial games, diffusion, flow matching, scaling**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    | [Hinton and Salakhutdinov (2006), *Reducing the Dimensionality of Data with Neural Networks*](https://www.science.org/doi/10.1126/science.1127647) | Science · peer-reviewed | The autoencoder reference named by the instructor notebook and an important historical representation-learning result. |
| [Kingma and Welling (2014), *Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114) | ICLR 2014 · peer-reviewed | Introduces stochastic variational inference with the reparameterization estimator. |
| [Goodfellow et al. (2014), *Generative Adversarial Nets*](https://proceedings.neurips.cc/paper_files/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html) | NeurIPS 2014 · peer-reviewed | Frames generation as a two-player minimax game. |
| [Arjovsky, Chintala, and Bottou (2017), *Wasserstein GAN*](https://proceedings.mlr.press/v70/arjovsky17a.html) | ICML 2017 · peer-reviewed | Uses an Earth-Mover-inspired objective to improve learning signals and diagnostics. |
| [Ho, Jain, and Abbeel (2020), *Denoising Diffusion Probabilistic Models*](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html) | NeurIPS 2020 · peer-reviewed | Establishes a high-quality denoising-diffusion training formulation. |
| [Lipman et al. (2023), *Flow Matching for Generative Modeling*](https://openreview.net/forum?id=PqvMRDCJT9t) | ICLR 2023 · peer-reviewed | Trains continuous normalizing flows by regressing vector fields without trajectory simulation. |
| [Zheng et al. (2025), *Scaling Diffusion Transformers Efficiently via μP*](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1bf3dbbd6346f50627e2ab1795f90435-Abstract-Conference.html) | NeurIPS 2025 · peer-reviewed | Extends maximal-update parameterization to diffusion Transformers for hyperparameter transfer across scale. |

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **Hinton and Salakhutdinov (2006), *Reducing the Dimensionality of Data with Neural Networks*** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **Zheng et al. (2025), *Scaling Diffusion Transformers Efficiently via μP*** is included as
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

    **Module-specific caution:** A scalar training objective may not track diversity or perceptual quality; use model-appropriate diagnostics.

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week 09 notebook.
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
