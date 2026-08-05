# ECE 567 Final Project — Full Presentation Explanation Notes

**Project title:** Optimizer Dynamics in Multimodal Late-Fusion Architectures: A Systematic Study of Gradient Starvation and Asymmetric Optimization for Skin Cancer Detection  
**Student:** Erol Külüşlü  
**Dataset / competition:** ISIC 2024 — Skin Cancer Detection with 3D-TBP / SLICE-3D  
**Purpose of this document:** These notes explain the project in a presentation-ready way, first in English and then in Turkish. They are written to help defend every major decision: what was done, why it was done, how it was implemented, what the results mean, what they prove, and what they do not prove.

---

# PART I — ENGLISH EXPLANATION NOTES

## 1. One-minute project summary

This project studies **how optimizer choice affects a multimodal medical AI model**, not simply how to get the highest Kaggle score. The task is skin cancer detection on the **ISIC 2024 Skin Cancer Detection with 3D-TBP** dataset. The model receives two different modalities:

1. **Image modality:** lesion image crops extracted from 3D total-body photography.
2. **Tabular modality:** engineered clinical and 3D-TBP metadata, such as lesion size, color statistics, border irregularity, asymmetry, location, and patient-related descriptors.

The main problem is that these two modalities are not equally easy to learn. The tabular features are already engineered and clinically meaningful, so the tabular branch can learn useful signal quickly. The image branch is a randomly initialized CNN, so it has to learn visual representations from pixels under extreme class imbalance. Therefore, the image branch can become weak or effectively inert, while the tabular branch dominates the prediction.

The project asks:

> If the multimodal architecture, dataset split, loss function, batch size, number of epochs, and seed are fixed, does changing the **branch-wise optimizer assignment** change the training dynamics of the image and tabular branches?

The answer from the controlled single-seed experiment is:

- Yes, optimizer assignment clearly changes **training dynamics**, gradient behavior, loss behavior, and validation performance.
- The asymmetric optimizer design gives the best validation AUC and lowest test loss.
- However, test AUC remains very similar between the strongest configurations, which supports the interpretation that final discrimination is mostly bounded by the dominant tabular modality.
- The project is therefore a controlled optimization-dynamics study, not a leaderboard-optimized Kaggle system.

---

## 2. Main aim of the paper

The primary aim is to examine the effect of **optimization techniques on multimodal late-fusion learning** under severe class imbalance.

The key idea is this:

> In multimodal medical learning, different branches may learn at different speeds. If one modality is easier to optimize, it can dominate the shared objective and reduce the contribution of the other modality. Optimizer choice should therefore be treated as a branch-wise design decision, not only as a global hyperparameter.

This is especially relevant in the ISIC 2024 setting because the dataset combines image crops with strong engineered 3D-TBP metadata. In this environment, many practical systems use engineering solutions such as modality-specific encoders, decoupled learning rates, tabular models, image backbones, and ensembles. These engineering choices suggest that practitioners already recognize modality imbalance, even if they do not always describe it theoretically.

The paper tries to connect this practical engineering behavior with theory:

1. **First-order optimization theory:** GD, SGD, momentum, Nesterov acceleration, AdaGrad, RMSprop, Adam, and AdamW.
2. **Multimodal fusion theory:** especially late fusion, where image and tabular branches are trained jointly.
3. **Gradient starvation and modality competition:** the idea that one modality can dominate training and suppress another modality.
4. **Dermatology application layer:** ISIC challenge history, SLICE-3D, skin-lesion images, and metadata fusion.

The main contribution is not “my model is clinically ready.” The main contribution is:

> A controlled demonstration that branch-wise optimizer assignment changes multimodal training behavior, and that final test discrimination can remain dominated by the stronger metadata modality even when image-branch optimizer dynamics change.

---

## 3. Kaggle competition and dataset explanation

### 3.1 What is the Kaggle competition?

The competition is **ISIC 2024 — Skin Cancer Detection with 3D-TBP**. The goal is to classify lesions as benign or malignant using lesion crops extracted from 3D total-body photographs and associated metadata. Each submission gives a probability score for each lesion.

The competition is medically sensitive because the positive class is rare and clinically important. In skin cancer screening, missing malignant lesions is much more dangerous than misclassifying some benign lesions. Therefore, the competition metric focuses on performance in a clinically sensitive region of the ROC curve, using **partial AUC above 80% true-positive rate**.

### 3.2 What is SLICE-3D?

SLICE-3D stands for **Skin Lesion Image Crops Extracted from 3D Total-Body Photography**. It contains approximately 400,000 lesion image crops extracted from 3D-TBP systems. Unlike classic dermoscopy datasets, these images are closer to non-dermoscopic total-body photography or smartphone-like screening conditions.

This matters because non-dermoscopic lesion crops are harder than dermoscopic images. Dermoscopy provides magnified and standardized lesion structure, while 3D-TBP crops are more realistic for large-scale screening but often visually less detailed.

### 3.3 Dataset used in the project

In the implementation, the training metadata table contains:

| Item | Value |
|---|---:|
| Total rows | 401,059 |
| Benign examples | 400,666 |
| Malignant examples | 393 |
| Positive rate | approximately 0.098% |

This is extremely imbalanced. A model that predicts everything as benign would achieve almost 99.9% accuracy, but it would detect zero cancers. That is why accuracy is not the correct metric here.

### 3.4 Working subset decision

The implementation uses a controlled subset of **50,000 samples**.

Important detail:

- All **393 malignant** examples are kept.
- Benign cases are sampled down to reach 50,000 total samples.
- The positive rate becomes approximately **0.79%**.

This is still highly imbalanced, but it is less extreme than the full dataset and computationally practical for controlled experiments.

### 3.5 Why this subset decision makes sense

The goal is not to train a production model on every possible sample. The goal is to isolate optimizer behavior. For that, the experiment must be controlled and repeatable within available compute.

Keeping all positives is crucial because the positive class is rare. Sampling benign cases reduces training cost while preserving all malignant examples. This gives a reasonable compromise:

- Still medically imbalanced.
- Still difficult.
- Much faster to train.
- Allows four optimizer configurations to be compared under the same conditions.

### 3.6 Kaggle result in the paper

The Kaggle late submission recorded:

| Kaggle score type | Score |
|---|---:|
| Public score | 0.02000 |
| Private score | 0.02000 |

This score should be interpreted carefully. It is **not the same metric** as the internal validation/test AUC. Kaggle uses partial AUC in a high-sensitivity region, while the internal experiments report full AUC, average precision, loss, and diagnostic curves.

The Kaggle result is included as external submission evidence, but the project is not framed as a leaderboard solution. The paper is framed as a controlled optimization study.

If asked why the Kaggle score is low, the correct answer is:

> The Kaggle score reflects a late-submission prototype, not a competition-optimized ensemble. The internal study intentionally uses a small from-scratch CNN and controlled optimizer comparisons to understand training dynamics. A competitive Kaggle solution would require full-data cross-validation, pretrained image backbones, gradient-boosted tabular models, ensembling, pAUC-specific optimization, calibration, and external augmentation.

---

## 4. Why this is an optimization project, not only a classification project

A simple classification project would ask:

> Which model gives the highest accuracy or AUC?

This project asks a deeper optimization question:

> When two modalities learn at different speeds, how does optimizer assignment affect the balance between branches?

The model is deliberately structured so that optimizer assignment can be changed branch by branch:

- Image branch optimizer can be changed independently.
- Tabular branch optimizer can be changed independently.
- Fusion head optimizer can be changed independently.

This allows the project to examine the optimizer as a **design variable**.

The project is therefore aligned with optimization for machine learning because it studies:

- Gradient descent behavior.
- Momentum and Nesterov acceleration.
- Adaptive learning-rate methods.
- Adam and AdamW.
- AdaGrad as a negative control.
- Branch-wise gradient norms.
- Gradient imbalance between modalities.
- BatchNorm drift as an internal training diagnostic.

---

## 5. Literature review map

The literature review should be explained as four connected streams.

### 5.1 Stream 1 — First-order optimization lineage

The optimizer discussion should not be a disconnected list. It should be presented as a lineage of update rules and effective learning-rate behavior.

#### Gradient Descent

Gradient descent updates all parameters using the full gradient:

```text
θ_{t+1} = θ_t - η ∇L(θ_t)
```

It is conceptually simple but expensive on large datasets.

#### Stochastic Gradient Descent

SGD uses one sample or mini-batches. It is noisy, but that noise can help in non-convex deep learning because it prevents the optimizer from following only a deterministic path.

#### Momentum

Momentum accumulates consistent gradient directions. It helps reduce oscillation and makes optimization faster in valleys and curved landscapes.

#### Nesterov Accelerated Gradient

Nesterov momentum looks ahead before computing the gradient. This often gives more stable behavior than ordinary momentum. In this project, it is used for the vision branch because a randomly initialized CNN needs sustained and stable representation learning.

#### AdaGrad

AdaGrad divides the gradient by the square root of accumulated squared gradients. It is useful when features are sparse, but its effective learning rate continuously decreases. For a randomly initialized CNN, this can be harmful because the image branch may stop learning too early.

That is why AdaGrad is used as a negative control on the vision branch.

#### RMSprop

RMSprop solves the aggressive decay problem of AdaGrad by using a moving average of squared gradients instead of a full cumulative sum. It is historically important, especially for nonstationary and recurrent settings.

#### Adam

Adam combines momentum-like first moments with RMSprop-like second moments. It is fast and robust but may let the easiest modality dominate when used uniformly across all branches.

#### AdamW

AdamW decouples weight decay from the adaptive update. This makes regularization cleaner than ordinary Adam with L2 penalty. It is used for the tabular and fusion branches because those branches are dense, low-dimensional, and well-suited to adaptive scaling.

### 5.2 Stream 2 — Multimodal fusion taxonomy

Multimodal fusion means combining different types of information.

Common strategies:

1. **Early fusion:** concatenate raw features early.
2. **Intermediate fusion:** exchange information inside hidden layers.
3. **Late fusion:** process each modality separately, then combine embeddings near the classifier.

This project uses **late fusion** because it allows independent branch-specific encoders and independent optimizers.

That is important because the experiment asks about optimizer assignment. If everything were fused too early, it would be harder to isolate image and tabular branch optimization.

### 5.3 Stream 3 — Gradient starvation and modality competition

The key literature idea is that multimodal models do not automatically use all modalities well.

Important concepts:

- A stronger or easier modality can dominate the loss.
- The weaker modality may receive insufficient useful gradient signal.
- Joint training can under-optimize one branch.
- A multimodal model can sometimes perform no better than the best unimodal branch.

Relevant mitigation methods include:

| Method | Main idea |
|---|---|
| Gradient Blending | Balance modality losses based on overfitting/generalization behavior. |
| OGM-GE | Dynamically modulate gradients using modality contribution discrepancy. |
| AGM | Adaptively modulate gradients to improve multimodal balance. |
| CGGM | Use classifier guidance and consider both gradient magnitude and direction. |
| MMPareto | Use unimodal assistance and Pareto-style thinking to improve multimodal learning. |

This project is positioned before those advanced methods. It asks a simpler and more controlled question:

> Before adding explicit gradient-balancing algorithms, what happens if we only change the optimizer assigned to each branch?

This is a valuable null/intermediate intervention. If optimizer assignment alone changes dynamics but not final test discrimination, that motivates stronger representation-level or gradient-balancing methods in future work.

### 5.4 Stream 4 — Dermatology and ISIC application layer

The dermatology literature provides the medical context:

- CNNs have shown strong performance in skin lesion classification.
- ISIC challenges provide benchmark datasets and evaluation protocols.
- ISIC 2024 / SLICE-3D focuses on lesion crops from 3D total-body photography.
- The metadata are not weak auxiliary information; they encode lesion geometry, color, asymmetry, location, and other clinically meaningful descriptors.

This is why the tabular branch can become dominant.

---

## 6. Full methodology explanation

### 6.1 Overall pipeline

The project pipeline is:

1. Load ISIC 2024 metadata and HDF5 images.
2. Create a controlled 50,000-sample subset.
3. Keep all positive malignant cases.
4. Split the subset into train, validation, and test folds.
5. Fit preprocessing only on training data.
6. Build image and tabular inputs.
7. Train the same late-fusion architecture under four optimizer configurations.
8. Track validation AUC, training loss, test AUC, average precision, confusion matrix, gradient ratio, and BatchNorm drift.
9. Compare optimizer dynamics and final metrics.
10. Produce Kaggle submission evidence separately.

### 6.2 Why train/validation/test split was used

The split was:

| Split | Size |
|---|---:|
| Train | 34,999 |
| Validation | 7,501 |
| Test | 7,500 |

The validation set is used to choose the best checkpoint per experiment. The test set is used only after training to evaluate the selected model.

This prevents evaluating the model on the same data used for model selection.

### 6.3 Why leakage-free preprocessing matters

For numeric features, medians and scaling parameters were fit only on the training fold. For categorical features, the one-hot schema was also derived from training data.

This matters because if medians, scaling, or category schema are computed before the split, validation/test information leaks into training. In medical AI, this can artificially improve results and make evaluation unreliable.

### 6.4 Tabular features

The tabular branch uses 63 features:

- 32 numeric features.
- 31 one-hot categorical features.

These include:

- Age approximation.
- Lesion diameter.
- CIELAB color statistics.
- Lesion area.
- Area-to-perimeter ratio.
- Border irregularity.
- Color irregularity.
- Asymmetry.
- Eccentricity.
- Anatomical site.
- 3D spatial coordinates.
- TBP tile type and lesion location.

These are strong engineered descriptors. They are not raw noisy metadata only. They already summarize clinically relevant lesion information.

### 6.5 Image branch

The image branch is a custom lightweight CNN. It is intentionally not a large pretrained model.

Why?

Because the goal is to expose optimizer behavior. If a very strong pretrained backbone were used, the image branch would start with powerful visual features, and the optimizer-dynamics question would be less isolated. A randomly initialized CNN makes the image branch a slower learner, which makes modality imbalance easier to observe.

### 6.6 Late-fusion architecture

The architecture is Y-shaped:

```text
Image crop  → CNN branch      → 256-d image embedding   → concatenate → fusion head → logit
Metadata    → Tabular MLP     → 256-d tabular embedding → concatenate → fusion head → logit
```

Parameter counts:

| Component | Parameters |
|---|---:|
| Vision branch | 454,688 |
| Tabular branch | 58,240 |
| Fusion head | 65,793 |
| Total | 578,721 |

This architecture was chosen because it provides separate parameter groups:

- `vision_params()`
- `tabular_params()`
- `fusion_params()`

That makes branch-wise optimizer assignment possible.

### 6.7 Loss function

The project uses **binary focal loss** with gamma = 2.

Focal loss is useful in imbalanced classification because it down-weights easy examples and focuses more on hard examples. In this dataset, almost all examples are benign, so ordinary loss could be dominated by easy benign cases.

However, the implementation does not use an alpha class-balancing term in the reported experiments. This helps explain why at threshold 0.5 all models predict the negative class. The models can still rank malignant cases higher than benign cases, producing high AUC, but the raw probabilities are not calibrated to cross 0.5.

Correct explanation:

> Focal loss helps ranking under imbalance, but the default 0.5 threshold is not clinically meaningful here. A deployment system would choose a validation threshold based on required sensitivity.

### 6.8 Metrics and diagnostics

The project reports several outputs because no single metric is enough.

| Metric / diagnostic | Why it is used |
|---|---|
| Validation AUC | Used to select best checkpoint and compare training behavior. |
| Test AUC | Threshold-free ranking performance on held-out data. |
| Average Precision | Important under rare-positive imbalance. |
| Test loss | Shows confidence and objective behavior. |
| Confusion matrix at 0.5 | Shows default threshold behavior, but not final clinical utility. |
| Gradient ratio | Measures aggregate tabular-to-image gradient signal. |
| BatchNorm drift | Shows internal image-branch statistics changing during training. |
| Wall time | Shows computational cost. |
| Kaggle pAUC | External competition evidence, but different from internal AUC. |

---

## 7. The four optimizer experiments

### 7.1 Experiment 1 — Uniform Adam

**Configuration:** Adam optimizer for all branches.

```text
Vision branch  → Adam
Tabular branch → Adam
Fusion head    → Adam
```

**Why this experiment was included:**

This is the naive baseline. Many deep learning projects use one global optimizer for the entire model. The purpose is to test what happens when all branches share the same adaptive optimizer.

**Interpretation:**

Uniform Adam is strong and performs well on test AUC. However, it can allow the easier tabular branch to dominate, because Adam adapts quickly to parameters that already receive useful signal.

**Result:**

- Validation AUC: 0.8873
- Test AUC: 0.9400
- Test AP: 0.2461
- Test loss: 0.0094

Uniform Adam has the best test AUC by a tiny amount, but the difference from asymmetric optimization is extremely small. This supports the idea that final test discrimination is dominated by the tabular modality.

### 7.2 Experiment 2 — Decoupled learning rates

**Configuration:** Adam-family optimization with different learning rates and weight decay per branch.

**Why this experiment was included:**

This tests a common engineering strategy: instead of changing optimizer family, adjust learning rates per branch. Practitioners often try to slow down or regularize one branch to rebalance multimodal training.

**Result:**

- Validation AUC: 0.8092
- Test AUC: 0.8705
- Test AP: 0.1215
- Test loss: 0.0118

This is the weakest result.

**Interpretation:**

Reducing the vision learning rate harms the branch that already needs strong sustained updates. The image branch is a slow learner; making its learning rate smaller does not help it compete with the tabular branch. This shows that branch balancing is not simply a matter of manually lowering one learning rate.

### 7.3 Experiment 3 — Asymmetric optimizer design

**Configuration:**

```text
Vision branch  → SGD + Nesterov momentum
Tabular branch → AdamW
Fusion head    → AdamW
```

**Why this experiment was included:**

This is the proposed design. It uses different optimizer families for different branch geometries.

Rationale:

- The CNN image branch is randomly initialized and needs stable feature learning. SGD with Nesterov momentum sustains movement and accumulates consistent descent directions.
- The tabular branch receives standardized engineered features. AdamW is suitable because it adapts per-parameter learning rates and uses decoupled weight decay.
- The fusion head is dense and low-dimensional, so AdamW is also appropriate.

**Result:**

- Validation AUC: 0.8966
- Test AUC: 0.9393
- Test AP: 0.2430
- Test loss: 0.0091

This gives the best validation AUC and lowest test loss.

**Interpretation:**

The asymmetric design produces the most favorable training behavior. It supports the main idea that optimizer assignment should be reasoned branch-wise in multimodal systems.

However, it should not be overclaimed as universally better than Adam. The test AUC is comparable to uniform Adam. The professional interpretation is:

> Asymmetric optimization improves validation dynamics and loss behavior, while final test discrimination remains bounded by dominant tabular information.

### 7.4 Experiment 4 — AdaGrad on vision as negative control

**Configuration:**

```text
Vision branch  → AdaGrad
Tabular branch → AdamW
Fusion head    → AdamW
```

**Why this experiment was included:**

AdaGrad has a monotonically shrinking effective learning rate. This makes it a poor match for a randomly initialized CNN that needs sustained learning. Therefore, it is used as a negative control for the image branch.

**Result:**

- Validation AUC: 0.8914
- Test AUC: 0.9333
- Test AP: 0.1831
- Test loss: 0.0093

**Interpretation:**

AdaGrad does not catastrophically hurt test AUC. This is important. It means that damaging the image branch does not strongly damage the final fused model. That supports the interpretation that the tabular branch is carrying most of the discriminative signal.

This result should be presented positively:

> The negative control confirms the dominant-modality interpretation. If the image branch were essential, crippling it should strongly reduce test performance. Since it does not, the fused model is likely relying mainly on tabular descriptors.

---

## 8. Main result table

| Experiment | Validation AUC | Test AUC | Test AP | Test loss | Main interpretation |
|---|---:|---:|---:|---:|---|
| Uniform Adam | 0.8873 | 0.9400 | 0.2461 | 0.0094 | Strong baseline; test discrimination dominated by tabular pathway. |
| Decoupled LR | 0.8092 | 0.8705 | 0.1215 | 0.0118 | Reducing vision LR harms the slow branch; LR decoupling alone is insufficient. |
| Asymmetric SGD+NAG / AdamW | 0.8966 | 0.9393 | 0.2430 | 0.0091 | Best validation AUC and lowest loss; strongest optimizer-dynamics result. |
| AdaGrad vision / AdamW | 0.8914 | 0.9333 | 0.1831 | 0.0093 | Negative control stays close, supporting tabular dominance. |

### Key interpretation

The results show two things at the same time:

1. **Optimizer assignment matters for training dynamics.**
   - Validation AUC differs.
   - Loss differs.
   - Gradient behavior differs.
   - BatchNorm drift differs.

2. **Final test discrimination is mostly governed by the dominant tabular branch.**
   - Uniform Adam and asymmetric optimization have nearly identical test AUC.
   - AdaGrad-on-vision remains close.
   - This implies that the image branch is not driving the final ranking strongly.

This is not a contradiction. It is the central finding.

---

## 9. What the confusion matrix means

All four experiments produce the same confusion matrix at threshold 0.5:

```text
[[7441, 0],
 [  59, 0]]
```

This means:

- True negatives: 7441
- False positives: 0
- False negatives: 59
- True positives: 0

At threshold 0.5, the model predicts every sample as benign.

This looks bad if interpreted as a deployed classifier, but it does not contradict high AUC. AUC measures how well the model ranks positives above negatives across all thresholds. The confusion matrix uses only one threshold.

Under extreme imbalance and focal loss, probabilities may remain below 0.5 even when positives receive higher scores than most negatives.

Correct explanation to professor:

> The model is a ranking model in this experiment. The 0.5 threshold is not clinically selected. For deployment, I would choose a threshold on the validation set to achieve a target sensitivity, for example 90% or 95% recall, then report specificity and precision at that threshold.

---

## 10. What the project proves

The project supports the following claims:

### Claim 1 — Optimizer choice is a branch-wise design variable

The experiment shows that changing the optimizer assigned to each branch changes validation behavior, gradient diagnostics, and loss. Therefore, in multimodal models, optimizer choice should not be treated only as one global hyperparameter.

### Claim 2 — The asymmetric optimizer design is the best validation configuration

The SGD+NAG / AdamW configuration achieved:

- Highest validation AUC.
- Lowest test loss.
- Strong training behavior.

This supports the idea that optimizers should be matched to branch geometry.

### Claim 3 — The tabular branch likely dominates final discrimination

Comparable test AUC between Uniform Adam and the asymmetric configuration, plus near-comparable AdaGrad-on-vision behavior, suggests that the image branch is weak or effectively inert. Final discrimination is mainly bounded by engineered tabular descriptors.

### Claim 4 — Learning-rate decoupling alone is insufficient

The decoupled-learning-rate experiment performs worst. This shows that simply changing learning rates without considering optimizer family and branch learning geometry can harm performance.

### Claim 5 — Kaggle score confirms prototype status, not leaderboard optimization

The Kaggle score is not presented as a top result. It confirms that the pipeline can produce an external submission, but the paper's scientific contribution is the controlled internal optimizer study.

---

## 11. What the project does not prove

It is important to be honest. The project does **not** prove:

- Clinical readiness.
- Universal superiority of asymmetric optimization.
- Statistical significance across seeds.
- That the image branch is definitively inert in every training setting.
- That the model is calibrated for deployment.
- That the method is competitive with top Kaggle ensembles.

The correct framing is:

> This is a controlled, single-seed exploratory study showing that optimizer assignment affects multimodal training dynamics and that the final discrimination pattern is consistent with tabular dominance.

That is strong, honest, and defensible.

---

## 12. Why each major decision was made

| Decision | Why it was made | What it caused / showed |
|---|---|---|
| Use ISIC 2024 / SLICE-3D | Modern, clinically relevant, multimodal, extremely imbalanced. | Makes the optimization problem realistic and difficult. |
| Use 50k subset | Allows controlled four-way comparison under limited compute. | Keeps all positives while reducing benign count. |
| Keep all positives | Positives are extremely rare. | Preserves malignant signal. |
| Use stratified split | Maintains class ratio across train/val/test. | Prevents one fold from having too few positives. |
| Use train-only preprocessing | Prevents leakage. | Makes validation/test more trustworthy. |
| Use late fusion | Allows separate image and tabular encoders. | Enables branch-wise optimizer assignment. |
| Use custom CNN | Makes image branch a true representation learner from scratch. | Exposes modality imbalance more clearly. |
| Use tabular MLP | Fits engineered metadata in a flexible nonlinear way. | Allows tabular branch to learn quickly. |
| Use focal loss | Addresses extreme imbalance by focusing on hard examples. | Helps ranking, but does not calibrate threshold 0.5. |
| Use AUC/AP | Better for rare positives than accuracy. | Shows ranking ability under imbalance. |
| Track gradient ratio | Directly observes branch optimization signal. | Supports discussion of modality imbalance. |
| Track BatchNorm drift | Observes internal image-branch state. | Shows optimizer affects hidden dynamics. |
| Use four optimizer configs | Creates controlled comparison. | Separates naive, partial, proposed, and negative-control settings. |
| Use single seed | Isolates optimizer variable under same initialization/split. | Good for controlled illustration, but needs future replication. |

---

## 13. Presentation structure

### Slide 1 — Title

Explain: This project is about optimizer dynamics in multimodal skin cancer detection.

### Slide 2 — Medical problem

Explain: Skin cancer detection is rare-positive, high-sensitivity, medically important. Accuracy is misleading.

### Slide 3 — Dataset and Kaggle competition

Explain:

- ISIC 2024 with 3D-TBP.
- 401,059 rows.
- Only 393 positives.
- Images + metadata.
- Kaggle metric is pAUC above 80% TPR.

### Slide 4 — Research gap

Explain:

- Multimodal models can suffer from modality competition.
- Practitioners use engineering tricks, but optimizer-level explanations are limited.
- My study asks whether branch-wise optimizer assignment changes training dynamics.

### Slide 5 — Literature map

Show four streams:

1. Optimizers.
2. Multimodal fusion.
3. Gradient starvation / balancing methods.
4. Dermatology / ISIC.

### Slide 6 — Methodology pipeline

Explain data loading, subset creation, preprocessing, model, optimizer configs, evaluation.

### Slide 7 — Architecture

Show Y-shaped late fusion:

- CNN image branch.
- MLP tabular branch.
- Concatenation.
- Fusion head.

### Slide 8 — Optimizer configurations

Explain each experiment and why it exists.

### Slide 9 — Results table

Show validation AUC, test AUC, AP, loss.

Main sentence:

> Asymmetric optimization gives the strongest validation behavior, while comparable test AUC reveals dominant tabular modality.

### Slide 10 — Gradient dynamics

Explain gradient ratio and BatchNorm drift. Emphasize training dynamics, not just final metric.

### Slide 11 — Kaggle result

Explain public/private score 0.02000. Be honest that this is prototype evidence, not leaderboard optimization.

### Slide 12 — Limitations and future work

Mention:

- Multi-seed runs.
- Patient-level split.
- Unimodal baselines.
- Calibration.
- Pretrained backbones.
- OGM-GE / Gradient Blending / CGGM / MMPareto.

### Slide 13 — Conclusion

Final message:

> The optimizer is not just a training detail. In multimodal medical learning, it controls how branches learn, even when final discrimination is limited by the dominant modality.

---

## 14. Professor Q&A preparation

### Q1. What exactly is your main research question?

**Answer:**  
The main question is whether branch-wise optimizer assignment changes the learning dynamics of a multimodal late-fusion model under severe class imbalance. I fix the architecture, data split, loss, batch size, epoch count, and seed, and change only the optimizer configuration. This isolates optimizer assignment as the independent variable.

### Q2. Why did you not simply optimize for the highest Kaggle score?

**Answer:**  
Because the scientific goal is optimizer analysis, not leaderboard engineering. A top Kaggle solution would require many additional components: pretrained backbones, cross-validation, ensembling, GBDT metadata models, external data, threshold tuning, and pAUC-specific optimization. Those would make it hard to isolate the effect of optimizer assignment. I intentionally use a controlled setup to study optimizer dynamics.

### Q3. Why use late fusion?

**Answer:**  
Late fusion allows the image and tabular modalities to have separate encoders. This is essential because I want to assign different optimizers to different branches. Early fusion would mix features too soon and make branch-wise optimizer analysis much less clean.

### Q4. Why is the tabular branch considered dominant?

**Answer:**  
The tabular input contains engineered 3D-TBP descriptors such as lesion size, color statistics, asymmetry, border irregularity, and anatomical location. These features already encode clinically meaningful information. The image branch, however, is randomly initialized and must learn visual features from pixels under extreme class imbalance. The results support this interpretation because damaging the vision optimizer with AdaGrad does not strongly degrade test AUC.

### Q5. Why did you use a custom CNN instead of a pretrained model?

**Answer:**  
A pretrained model would probably improve performance, but it would change the scientific question. The goal here is to observe optimizer dynamics when the image branch must learn from scratch. A pretrained model would already contain visual representations, making it harder to isolate how optimizer assignment affects early representation learning.

### Q6. Why use focal loss?

**Answer:**  
The dataset is extremely imbalanced. Focal loss reduces the influence of easy benign examples and focuses learning on harder cases. This is appropriate for rare-positive detection. However, because the reported focal loss does not use an alpha balancing term, it is not expected to produce calibrated probabilities at threshold 0.5.

### Q7. Why do all confusion matrices predict all benign at threshold 0.5?

**Answer:**  
Because the class prevalence is extremely low and the models are not calibrated decision rules. AUC can be high even if all probabilities are below 0.5, as long as positives are ranked higher than negatives. A clinical model should choose a threshold on validation data to meet a sensitivity target, not use 0.5 by default.

### Q8. Why is Uniform Adam slightly better on test AUC than the proposed method?

**Answer:**  
The difference is tiny: 0.9400 versus 0.9393. I do not claim universal test superiority. The asymmetric method is strongest on validation AUC and loss, and it gives the most favorable optimizer-dynamics interpretation. The comparable test AUC is part of the finding: final discrimination appears bounded by the tabular modality.

### Q9. What does the AdaGrad negative control prove?

**Answer:**  
AdaGrad on the vision branch should be a poor choice because its effective learning rate decays monotonically. Since its test AUC remains close to the best configurations, it suggests that the image branch is not the main source of final discrimination. This supports the dominant-tabular-modality interpretation.

### Q10. Why did decoupled learning rates perform worst?

**Answer:**  
Because reducing the vision learning rate slows the branch that already needs sustained representation learning. It does not automatically transfer useful learning pressure from tabular to image. This shows that balancing branches is not only about setting different learning rates; optimizer family and branch geometry matter.

### Q11. What does gradient ratio measure?

**Answer:**  
It measures the aggregate magnitude of gradient signal in the tabular branch relative to the image branch. A high tabular-to-image ratio suggests that the tabular branch receives stronger optimization signal. It is a diagnostic, not a final proof. It should be interpreted together with validation AUC, loss, and negative-control behavior.

### Q12. What is BatchNorm drift?

**Answer:**  
BatchNorm drift measures how much the running statistics in the image branch change during training. It shows that optimizer choice affects internal representation dynamics, even when final test AUC remains similar.

### Q13. What is the main weakness of the project?

**Answer:**  
The main weakness is that the results are single-seed and do not include explicit image-only and tabular-only baselines. The correct next step is to run multiple seeds, add unimodal baselines, use patient-grouped splits, and report confidence intervals. In the paper, I present my results as a controlled exploratory study, not as final clinical evidence.

### Q14. Why include Kaggle if the score is not strong?

**Answer:**  
The Kaggle result shows that the pipeline can produce an official external submission. But the Kaggle score is not the primary claim. The primary claim is internal controlled analysis of optimizer dynamics. The Kaggle metric is partial AUC above 80% TPR, which differs from internal full AUC.

### Q15. What would make this work stronger?

**Answer:**  
The most important additions would be image-only and tabular-only baselines, multi-seed experiments with confidence intervals, patient-level splits, validation-based threshold calibration, and one gradient-balancing method such as OGM-GE or Gradient Blending. A pretrained CNN backbone would also test whether representation quality changes the role of optimizer assignment.

---

## 15. Minimal crucial improvements to make in the paper text

These are the most important text-level improvements, without changing the old code:

1. Clearly state that the project is a **controlled single-seed exploratory study**.
2. Present the image branch as **effectively weak/inert under this setup**, not absolutely useless in every setting.
3. Explain that comparable test AUC is **consistent with tabular dominance**, not a failure.
4. Avoid claiming that asymmetric optimization universally beats Adam.
5. Emphasize that asymmetric optimization gives the best validation AUC and lowest loss.
6. Explain the default 0.5 confusion matrix as a threshold/calibration issue.
7. Explain Kaggle score as external prototype evidence, not leaderboard performance.
8. Remove all course/midterm/scaffolding language from the paper.
9. Use only relevant foundational and recent references.
10. Keep limitations honest but short and controlled.

---

## 16. Best final conclusion to say out loud

A strong final presentation conclusion would be:

> In this project, I did not only train a multimodal classifier; I studied how optimizer assignment changes the training dynamics of a multimodal medical model. The ISIC 2024 dataset is extremely imbalanced and contains both image and engineered tabular information. Because the tabular descriptors are already clinically meaningful, they behave as the dominant modality, while the randomly initialized CNN is a slower learner. By fixing the architecture and changing only the optimizer assignment, I found that asymmetric optimization gives the best validation AUC and lowest loss, while comparable test AUC across strong configurations indicates that final discrimination is still bounded by the tabular branch. Therefore, the main lesson is that branch-wise optimizer design matters for training dynamics, but optimizer assignment alone is not enough to fully solve modality imbalance. Future work should combine optimizer design with stronger representation learning and explicit gradient-balancing methods.

---

# PART II — TÜRKÇE AÇIKLAMA NOTLARI

## 1. Projenin bir dakikalık özeti

Bu proje yalnızca “en yüksek Kaggle skoru nasıl alınır?” sorusuna cevap vermek için yapılmadı. Asıl amaç, **çok modlu bir medikal yapay zekâ modelinde optimizer seçiminin eğitim dinamiklerini nasıl etkilediğini** incelemekti.

Görev, **ISIC 2024 Skin Cancer Detection with 3D-TBP** veri setinde deri kanseri tespiti yapmaktır. Model iki farklı veri türü kullanır:

1. **Görüntü verisi:** 3D total-body photography sistemlerinden çıkarılmış lezyon görüntü kırpımları.
2. **Tabular / metadata verisi:** lezyon boyutu, renk istatistikleri, sınır düzensizliği, asimetri, konum ve hasta/lezyon bilgileri gibi yapılandırılmış özellikler.

Buradaki temel problem şudur: Bu iki veri türü aynı hızda öğrenilmez. Metadata özellikleri zaten mühendislikten geçirilmiş, klinik olarak anlamlı ve düşük boyutlu özelliklerdir. Bu yüzden tabular branch hızlı öğrenebilir. Görüntü branch’i ise sıfırdan başlatılan bir CNN’dir ve ham piksellerden özellik öğrenmek zorundadır. Üstelik veri aşırı dengesizdir: kötü huylu örnekler çok azdır.

Bu nedenle tabular branch baskın hale gelebilir, image branch ise zayıf veya pratikte etkisiz kalabilir.

Projenin ana sorusu:

> Mimari, veri bölünmesi, loss function, batch size, epoch sayısı ve random seed sabit tutulduğunda, sadece branch bazlı optimizer seçimini değiştirmek görüntü ve tabular branch’lerin eğitim dinamiklerini değiştirir mi?

Sonuç:

- Evet, optimizer seçimi eğitim dinamiklerini değiştiriyor.
- Asimetrik optimizer tasarımı en yüksek validation AUC ve en düşük test loss değerini veriyor.
- Fakat en iyi konfigürasyonların test AUC değerleri birbirine çok yakın. Bu da final ayrım gücünün büyük ölçüde tabular branch tarafından sınırlandığını gösteriyor.
- Bu çalışma bir leaderboard çözümü değil; kontrollü bir optimizer dynamics çalışmasıdır.

---

## 2. Makalenin ana amacı

Makalenin ana amacı, **şiddetli sınıf dengesizliği altında multimodal late-fusion bir modelde optimizer tekniklerinin etkisini incelemektir**.

Temel fikir:

> Çok modlu modellerde farklı branch’ler farklı hızlarda öğrenebilir. Daha kolay öğrenilen modality, ortak loss üzerinde baskın hale gelebilir ve diğer modality’nin etkili şekilde öğrenmesini engelleyebilir. Bu nedenle optimizer seçimi yalnızca genel bir hiperparametre değil, branch bazlı düşünülmesi gereken bir tasarım kararıdır.

Bu fikir ISIC 2024 veri setinde özellikle önemlidir çünkü veri setinde güçlü mühendislik özellikleri vardır. Bu özellikler görüntüden bağımsız olarak önemli klinik sinyaller taşıyabilir. Bu yüzden tabular branch’in baskın olması mantıklıdır.

Makale dört literatür akışını birleştirir:

1. **Birinci dereceden optimizasyon yöntemleri:** GD, SGD, momentum, Nesterov, AdaGrad, RMSprop, Adam, AdamW.
2. **Multimodal fusion:** özellikle görüntü + tabular medikal AI için late fusion.
3. **Gradient starvation ve modality competition:** bir modality’nin diğerini baskılaması.
4. **Dermatoloji uygulaması:** ISIC yarışmaları, SLICE-3D, 3D-TBP görüntüleri ve metadata fusion.

Ana katkı şu şekilde ifade edilmelidir:

> Bu çalışma, branch-wise optimizer seçiminin multimodal eğitim dinamiklerini değiştirdiğini ve final test ayrım gücünün baskın metadata modality tarafından sınırlandırılabileceğini kontrollü bir deneyle göstermektedir.

---

## 3. Kaggle yarışması ve veri seti

### 3.1 Kaggle yarışması nedir?

Yarışma **ISIC 2024 — Skin Cancer Detection with 3D-TBP** yarışmasıdır. Amaç, 3D total-body photography görüntülerinden çıkarılan lezyon kırpımları ve metadata kullanarak lezyonun benign mi malignant mı olduğunu tahmin etmektir.

Her örnek için model bir olasılık üretir. Yarışma metriği, yüksek duyarlılık bölgesine odaklanan **80% TPR üzerindeki partial AUC** metriğidir. Çünkü medikal tarama senaryosunda kanserli vakayı kaçırmak çok ciddi bir hatadır.

### 3.2 SLICE-3D nedir?

SLICE-3D, 3D total-body photography sistemlerinden çıkarılmış yaklaşık 400 bin lezyon görüntüsünü içeren bir veri setidir. Klasik dermoskopi veri setlerinden farklı olarak, bu görüntüler dermoskopik büyütme ile değil, daha gerçekçi total-body tarama görüntülerinden elde edilir.

Bu nedenle görüntü kısmı daha zordur. Dermoskopi görüntülerinde lezyon detayları daha belirgindir; 3D-TBP kırpımlarında ise sinyal daha zayıf olabilir.

### 3.3 Projede kullanılan veri

Implementation tarafında training metadata tablosu:

| Bilgi | Değer |
|---|---:|
| Toplam satır | 401,059 |
| Benign örnek | 400,666 |
| Malignant örnek | 393 |
| Pozitif oran | yaklaşık 0.098% |

Bu aşırı dengesiz bir veri setidir. Her şeye benign diyen bir model neredeyse %99.9 accuracy alabilir ama hiçbir kanseri yakalayamaz. Bu yüzden accuracy bu problemde anlamsızdır.

### 3.4 Neden 50,000 örneklik subset kullanıldı?

Projede 50,000 örneklik kontrollü bir subset kullanıldı.

Önemli nokta:

- 393 malignant örneğin tamamı korundu.
- Benign örnekler örneklenerek toplam 50,000’e tamamlandı.
- Pozitif oran yaklaşık 0.79% oldu.

Bu oran hâlâ çok dengesizdir ama deneyleri daha hızlı ve kontrollü yapmaya izin verir.

### 3.5 Bu karar neden mantıklı?

Amaç production-level model eğitmek değil, optimizer davranışını izole etmektir. Tüm pozitifleri koruyup benignleri azaltmak, nadir sınıf sinyalini kaybetmeden hesaplama maliyetini düşürür.

Bu sayede dört optimizer konfigürasyonu aynı şartlarda karşılaştırılabilir.

### 3.6 Kaggle sonucu nasıl açıklanmalı?

Kaggle late submission sonucu:

| Kaggle skor türü | Skor |
|---|---:|
| Public score | 0.02000 |
| Private score | 0.02000 |

Bu skor, paper içindeki internal validation/test AUC ile aynı şey değildir. Kaggle pAUC kullanır, paper ise full AUC, average precision, loss ve training diagnostics raporlar.

Hocaya şu şekilde açıklanmalı:

> Kaggle skoru leaderboard odaklı optimize edilmiş bir sistemin sonucu değildir. Bu skor, pipeline’ın dış yarışma formatında submission üretebildiğini gösterir. Asıl bilimsel katkı, kontrollü branch-wise optimizer deneyidir.

---

## 4. Bu proje neden sadece classification projesi değil?

Basit bir classification projesi şu soruyu sorardı:

> Hangi model en yüksek AUC verir?

Bu proje daha farklı bir soru soruyor:

> İki modality farklı hızlarda öğrenirken, optimizer assignment bu branch’lerin eğitim dengesini nasıl etkiler?

Bu yüzden modelde branch’ler ayrıdır:

- Image branch ayrı.
- Tabular branch ayrı.
- Fusion head ayrı.

Her birine farklı optimizer atanabilir. Bu da optimizer’ı bir tasarım değişkeni haline getirir.

---

## 5. Literatür incelemesi nasıl anlatılmalı?

### 5.1 Optimizasyon çizgisi

Literatür GD’den AdamW’ye doğru bir gelişim çizgisi olarak anlatılmalı.

#### Gradient Descent

Tüm veri üzerinden gradient hesaplar. Basit ama büyük veride pahalıdır.

#### SGD

Mini-batch kullanır. Gürültülüdür ama deep learning’de bu gürültü bazen faydalıdır.

#### Momentum

Önceki gradient yönlerini biriktirir, zig-zag hareketi azaltır.

#### Nesterov

Gradient’i ileri bakış noktasında hesaplar. CNN branch için daha stabil olabilir.

#### AdaGrad

Her parametre için geçmiş kare gradientleri biriktirir. Sparse problemlerde iyidir ama effective learning rate sürekli azalır. Bu yüzden sıfırdan öğrenen CNN için kötü olabilir.

#### RMSprop

AdaGrad’in sürekli küçülme problemini moving average ile hafifletir.

#### Adam

Momentum ve RMSprop fikrini birleştirir. Hızlıdır ama tüm branch’lere aynı şekilde uygulanırsa kolay modality’nin baskın hale gelmesine izin verebilir.

#### AdamW

Weight decay’i adaptive update’ten ayırır. Tabular ve fusion branch için uygundur.

### 5.2 Multimodal fusion

Fusion türleri:

1. Early fusion.
2. Intermediate fusion.
3. Late fusion.

Bu projede late fusion kullanıldı çünkü branch’leri ayrı tutar ve branch-wise optimizer assignment yapılmasını sağlar.

### 5.3 Gradient starvation ve modality competition

Buradaki ana fikir şudur:

> Multimodal model daha fazla veri türü aldığı için otomatik olarak her modality’yi iyi kullanmaz. Kolay modality daha hızlı öğrenir ve zor modality’nin öğrenmesini baskılayabilir.

Bu problemi çözmek için literatürde Gradient Blending, OGM-GE, AGM, CGGM, MMPareto gibi yöntemler vardır.

Bu proje bu gelişmiş yöntemleri kullanmadan önce şu soruyu sorar:

> Sadece optimizer assignment değiştirilirse ne olur?

Bu sade ve kontrollü bir sorudur.

### 5.4 Dermatoloji ve ISIC bağlamı

Deri kanseri sınıflandırmasında CNN’ler başarılı olmuştur. ISIC yarışmaları bu alanda önemli benchmark sağlar. ISIC 2024 ise 3D-TBP kırpımları ve metadata ile daha gerçekçi bir tarama senaryosu sunar.

Metadata özellikleri klinik olarak anlamlı olduğu için tabular branch’in güçlü olması beklenir.

---

## 6. Methodology detaylı açıklama

### 6.1 Genel pipeline

Adımlar:

1. Metadata ve HDF5 görüntüleri yükle.
2. 50,000 örneklik subset oluştur.
3. Tüm malignant örnekleri koru.
4. Train/validation/test split yap.
5. Preprocessing istatistiklerini sadece train üzerinde fit et.
6. Image tensor ve tabular vector oluştur.
7. Aynı mimariyi dört optimizer konfigürasyonu ile eğit.
8. AUC, AP, loss, confusion matrix, gradient ratio, BatchNorm drift raporla.
9. Kaggle submission evidence ekle.

### 6.2 Split neden böyle?

| Split | Boyut |
|---|---:|
| Train | 34,999 |
| Validation | 7,501 |
| Test | 7,500 |

Validation set best checkpoint seçmek için kullanılır. Test set ise final değerlendirme içindir.

### 6.3 Leakage-free preprocessing neden önemli?

Median imputation, standard scaling ve one-hot schema sadece training fold üzerinden oluşturuldu. Eğer bunlar split öncesi yapılsaydı validation/test bilgisi training’e sızardı. Medikal AI’da bu ciddi bir metodolojik hatadır.

### 6.4 Tabular input

Tabular input 63 boyutludur:

- 32 numeric feature.
- 31 categorical dummy feature.

Bunlar lezyon boyutu, renk, asimetri, sınır düzensizliği, konum ve 3D koordinat bilgileri içerir. Bu yüzden tabular branch zayıf bir yardımcı kaynak değil, güçlü bir bilgi kaynağıdır.

### 6.5 Image branch

Image branch custom lightweight CNN’dir. Pretrained değildir.

Bunun sebebi:

> Amaç en güçlü image modelini kullanmak değil, sıfırdan öğrenen image branch üzerinde optimizer dinamiklerini gözlemlemektir.

### 6.6 Late fusion mimarisi

Mimari:

```text
Görüntü → CNN → 256-d embedding
Metadata → MLP → 256-d embedding
İki embedding concatenate edilir → fusion head → tek logit
```

Parametre sayıları:

| Bileşen | Parametre |
|---|---:|
| Vision branch | 454,688 |
| Tabular branch | 58,240 |
| Fusion head | 65,793 |
| Toplam | 578,721 |

Bu yapı branch-wise optimizer deneyini mümkün kılar.

### 6.7 Loss function

Binary focal loss, gamma = 2 kullanıldı.

Sebep:

- Veri çok dengesiz.
- Kolay benign örneklerin loss’u domine etmesi istenmiyor.
- Daha zor örneklere odaklanmak isteniyor.

Fakat alpha class balancing kullanılmadığı için threshold 0.5’te pozitif tahmin çıkmaması beklenebilir. Bu bir calibration problemidir.

### 6.8 Metrikler

| Metrik | Neden kullanıldı? |
|---|---|
| Validation AUC | Model seçimi ve eğitim davranışı. |
| Test AUC | Threshold-free ranking performance. |
| Average Precision | Nadir pozitif sınıfta daha anlamlı. |
| Loss | Objective davranışı. |
| Confusion matrix | Varsayılan threshold etkisini göstermek için. |
| Gradient ratio | Branch’ler arası optimizer sinyali. |
| BatchNorm drift | Image branch iç dinamikleri. |
| Kaggle pAUC | Harici yarışma kanıtı. |

---

## 7. Dört deneyin açıklaması

### 7.1 Experiment 1 — Uniform Adam

Tüm branch’lerde Adam kullanıldı.

Amaç:

> Global tek optimizer kullanımı ne kadar güçlü ve ne kadar dengesiz?

Sonuç:

- Validation AUC: 0.8873
- Test AUC: 0.9400
- Test AP: 0.2461
- Loss: 0.0094

Yorum:

Uniform Adam güçlü bir baseline’dır. Test AUC çok yüksektir. Ancak bu, tabular branch’in baskın olabileceği yorumuyla uyumludur.

### 7.2 Experiment 2 — Decoupled learning rates

Learning rate branch’lere göre değiştirildi.

Sonuç:

- Validation AUC: 0.8092
- Test AUC: 0.8705
- Test AP: 0.1215
- Loss: 0.0118

Yorum:

Vision learning rate’i azaltmak, zaten yavaş öğrenen image branch’i daha da yavaşlatır. Bu yüzden en kötü sonuç bu deneyde gelmiştir.

### 7.3 Experiment 3 — Asymmetric optimizer

```text
Vision → SGD + Nesterov
Tabular → AdamW
Fusion → AdamW
```

Sonuç:

- Validation AUC: 0.8966
- Test AUC: 0.9393
- Test AP: 0.2430
- Loss: 0.0091

Yorum:

Bu en iyi validation AUC ve en düşük loss sonucudur. Branch geometry’ye göre optimizer seçmek mantıklıdır.

### 7.4 Experiment 4 — AdaGrad vision negative control

Vision branch için AdaGrad, diğerleri için AdamW kullanıldı.

Sonuç:

- Validation AUC: 0.8914
- Test AUC: 0.9333
- Test AP: 0.1831
- Loss: 0.0093

Yorum:

AdaGrad image branch için kötü bir optimizer olarak seçildi. Buna rağmen test AUC çok düşmüyor. Bu da image branch’in final tahminde çok belirleyici olmadığını ve tabular branch’in baskın olduğunu destekler.

---

## 8. Ana sonuç tablosu

| Deney | Validation AUC | Test AUC | Test AP | Test loss | Yorum |
|---|---:|---:|---:|---:|---|
| Uniform Adam | 0.8873 | 0.9400 | 0.2461 | 0.0094 | Güçlü baseline; test performansı tabular branch ile açıklanabilir. |
| Decoupled LR | 0.8092 | 0.8705 | 0.1215 | 0.0118 | Learning-rate decoupling tek başına yeterli değil. |
| Asymmetric | 0.8966 | 0.9393 | 0.2430 | 0.0091 | En iyi validation AUC ve en düşük loss. |
| AdaGrad vision | 0.8914 | 0.9333 | 0.1831 | 0.0093 | Negative control, tabular dominance yorumunu destekler. |

Ana yorum:

> Optimizer seçimi eğitim dinamiklerini değiştiriyor; fakat final test ayrım gücü büyük ölçüde tabular branch tarafından belirleniyor.

---

## 9. Confusion matrix nasıl anlatılmalı?

Threshold 0.5 için tüm modeller:

```text
[[7441, 0],
 [  59, 0]]
```

Bu, tüm örneklerin benign tahmin edildiği anlamına gelir.

Bu sonuç AUC ile çelişmez çünkü:

- AUC threshold-free bir ranking metriğidir.
- Confusion matrix tek bir threshold’a bağlıdır.
- Aşırı dengesiz veride 0.5 threshold genellikle anlamsızdır.

Doğru açıklama:

> Model malignant örnekleri benignlerden daha yukarı sıralayabilir ama olasılıklar 0.5’in üzerine çıkmayabilir. Klinik kullanım için threshold validation set üzerinde sensitivity hedefiyle seçilmelidir.

---

## 10. Proje neyi kanıtlıyor?

### 10.1 Optimizer branch-wise düşünülmeli

Farklı optimizer assignment’ları farklı eğitim davranışı üretiyor. Bu yüzden multimodal modellerde optimizer tek global seçenek olarak düşünülmemeli.

### 10.2 Asymmetric tasarım en iyi validation davranışı verdi

Asymmetric konfigürasyon en iyi validation AUC ve en düşük loss değerini verdi.

### 10.3 Tabular branch final ayrım gücünü domine ediyor

Uniform Adam, asymmetric ve AdaGrad-on-vision test AUC değerlerinin yakın olması, final performance’ın büyük ölçüde tabular branch tarafından taşındığını gösteriyor.

### 10.4 Decoupled LR tek başına yeterli değil

Sadece learning rate değiştirmek branch imbalance problemini çözmez.

---

## 11. Proje neyi kanıtlamıyor?

Bu proje şunları kanıtlamaz:

- Klinik kullanıma hazır bir model olduğunu.
- Asymmetric optimization’ın her zaman Adam’dan üstün olduğunu.
- Sonuçların multi-seed istatistiksel olarak kesin olduğunu.
- Image branch’in her koşulda etkisiz olduğunu.
- Kaggle leaderboard için optimize edilmiş bir sistem olduğunu.

Doğru çerçeve:

> Bu çalışma, kontrollü ve single-seed bir optimizer dynamics analizidir.

---

## 12. Hocanın sorabileceği kritik sorular ve cevaplar

### S1. Ana araştırma sorunuz nedir?

**Cevap:**  
Branch-wise optimizer assignment’ın multimodal late-fusion bir modelde eğitim dinamiklerini değiştirip değiştirmediğini inceliyorum. Mimari, split, loss, batch size, epoch ve seed sabit; sadece optimizer değişiyor.

### S2. Neden Kaggle skorunu maksimize etmediniz?

**Cevap:**  
Çünkü hedef leaderboard engineering değil, optimizer etkisini izole etmekti. Kaggle için pretrained backbone, GBDT, ensemble, CV, pAUC tuning gibi birçok ek bileşen gerekir. Bunlar optimizer etkisini izole etmeyi zorlaştırırdı.

### S3. Neden late fusion?

**Cevap:**  
Late fusion branch’leri ayrı tutar ve her branch’e farklı optimizer atamama izin verir.

### S4. Neden tabular branch baskın?

**Cevap:**  
Tabular features klinik olarak anlamlı mühendislik özellikleri içeriyor. Image branch ise ham piksellerden sıfırdan öğreniyor. AdaGrad-on-vision deneyinin test AUC’yi çok düşürmemesi bu yorumu destekliyor.

### S5. Neden pretrained model kullanmadınız?

**Cevap:**  
Pretrained model performance’ı artırabilir ama optimizer dynamics’i izole etmeyi zorlaştırır. Ben image branch’in sıfırdan öğrenme sürecini görmek istedim.

### S6. Neden focal loss?

**Cevap:**  
Çünkü veri çok dengesiz. Focal loss kolay benign örneklerin etkisini azaltır ve daha zor örneklere odaklanır.

### S7. Confusion matrix neden tüm benign?

**Cevap:**  
0.5 threshold klinik olarak seçilmedi. AUC ranking metriğidir. Model ranking yapabilir ama olasılıklar 0.5’i geçmeyebilir. Klinik threshold validation set üzerinde sensitivity hedefine göre seçilmelidir.

### S8. Uniform Adam test AUC’de neden çok az daha iyi?

**Cevap:**  
Fark çok küçük: 0.9400 ve 0.9393. Ben universal superiority iddia etmiyorum. Asymmetric en iyi validation AUC ve loss sonucunu veriyor; test AUC yakınlığı ise tabular dominance yorumunu destekliyor.

### S9. AdaGrad negative control ne gösteriyor?

**Cevap:**  
Image branch kötü optimizer ile bile final test AUC çok düşmüyor. Bu, image branch’in final prediction’da ana taşıyıcı olmadığını gösteriyor.

### S10. En önemli limitation nedir?

**Cevap:**  
Single seed ve unimodal baseline eksikliği. Sonraki adım multi-seed, confidence interval, patient-group split ve image-only/tabular-only baseline eklemek olmalı.

---

## 13. Sunumda kullanılabilecek güçlü sonuç cümlesi

> Bu çalışmada yalnızca bir multimodal classifier eğitmedim; optimizer assignment’ın multimodal medikal modelde branch’lerin öğrenme dinamiklerini nasıl değiştirdiğini inceledim. ISIC 2024 veri seti aşırı dengesiz ve hem görüntü hem metadata içeriyor. Metadata özellikleri klinik olarak anlamlı olduğu için tabular branch baskın hale geliyor; sıfırdan eğitilen CNN ise daha yavaş öğreniyor. Mimariyi sabit tutup sadece optimizer assignment’ı değiştirdiğimde, asymmetric optimizer en iyi validation AUC ve en düşük loss değerini verdi. Fakat test AUC değerlerinin yakın olması, final ayrım gücünün büyük ölçüde tabular branch tarafından sınırlandığını gösteriyor. Bu yüzden ana sonuç şudur: branch-wise optimizer design eğitim dinamikleri için önemlidir, ancak modality imbalance problemini tek başına tamamen çözmek için yeterli değildir.

---

# PART III — RECOMMENDED PAPER-SIDE IMPROVEMENTS WITHOUT CHANGING CODE

These are text and framing improvements only. They do not require rerunning the notebook.

## A. Methodology section improvements

Add more explicit explanation of:

1. Why the subset is 50k.
2. Why all positives are kept.
3. Why train-only preprocessing is necessary.
4. Why late fusion is the correct architecture for branch-wise optimizer study.
5. Why custom CNN is used instead of pretrained CNN.
6. Why AdamW is selected for tabular/fusion.
7. Why SGD+NAG is selected for image.
8. Why AdaGrad is used as a negative control.
9. Why focal loss explains the threshold behavior.
10. Why metrics are ranking-oriented rather than accuracy-oriented.

## B. Results and Discussion section improvements

Make the discussion follow this order:

1. Start with validation AUC and loss.
2. Explain asymmetric optimizer as strongest validation/loss behavior.
3. Then explain comparable test AUC as tabular dominance.
4. Use AdaGrad-on-vision as evidence that the image branch is weak/inert under this setup.
5. Explain decoupled LR failure as a lesson.
6. Explain all-negative threshold as calibration, not ranking failure.
7. Finish with scope: single-seed controlled exploratory study.

## C. Conclusion section improvements

Do not end with “my model performed best.” End with:

- Optimizer assignment changes training dynamics.
- Asymmetric assignment gives strongest validation behavior.
- Test performance is bounded by dominant tabular descriptors.
- Optimizer choice alone is not enough; future work needs representation-level and gradient-balancing methods.

---

# PART IV — REFERENCES TO KNOW FOR PRESENTATION

You do not need to explain every paper in detail, but you should know why each group matters.

## Optimization foundations

- Robbins and Monro — stochastic approximation.
- Polyak — momentum.
- Nesterov — accelerated gradient.
- Duchi et al. — AdaGrad.
- Kingma and Ba — Adam.
- Loshchilov and Hutter — AdamW.
- Wilson et al. — adaptive methods and generalization.

## Multimodal imbalance

- Wang, Tran, Feiszli — Gradient Blending and why multimodal training is hard.
- Pezeshki et al. — Gradient Starvation.
- Huang et al. — Modality Competition.
- Peng et al. — OGM-GE.
- Li et al. — AGM.
- Guo et al. — CGGM.
- Wei et al. — MMPareto.

## Dermatology and ISIC

- Esteva et al. — CNNs for dermatologist-level skin cancer classification.
- ISIC challenge series — public benchmark ecosystem.
- Kurtansky et al. — SLICE-3D dataset.
- ISIC 2024 Kaggle competition — 3D-TBP skin cancer detection and pAUC evaluation.

---

# PART V — FINAL DEFENSE POSITION

Your safest and strongest defense is this:

> I am not claiming that this is the best possible skin cancer detector. I am claiming that, under a controlled multimodal late-fusion setup, branch-wise optimizer assignment measurably changes training dynamics. The asymmetric optimizer design gives the strongest validation/loss behavior, while comparable test AUC across well-behaved settings is scientifically meaningful because it indicates dominant tabular metadata. This is consistent with modality competition literature and motivates future work using unimodal baselines, multi-seed confidence intervals, patient-level splits, pretrained image encoders, and explicit gradient-balancing methods.

This position is honest, technically defensible, and aligned with the current code and paper.
