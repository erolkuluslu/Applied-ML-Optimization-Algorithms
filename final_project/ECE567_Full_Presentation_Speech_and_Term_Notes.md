# ECE 567 Presentation Speech Notes

**Project:** Optimizer Dynamics in Multimodal Late-Fusion Architectures for ISIC 2024 Skin Cancer Detection with 3D-TBP  
**Presenter:** Erol Külüşlü  
**Target:** 10-minute professor presentation  
**Purpose of this document:** This is a full slide-by-slide speech script, plus simple explanations of every technical term you may need during the presentation.

---

# 0. The Core Message You Must Remember

Use this sentence as the mental center of the whole presentation:

> **I am not trying to beat the Kaggle leaderboard. I am studying how optimizer assignment changes the training dynamics of a multimodal medical model when one modality, the engineered tabular metadata, is much easier to learn than the image modality.**

A shorter version:

> **The project asks whether optimizer choice should be treated as a branch-wise design decision in multimodal medical AI, not just as one global hyperparameter.**

The main idea:

- The model has two input branches: image and tabular metadata.
- These two branches are not equally easy to optimize.
- The tabular metadata contains engineered 3D-TBP descriptors that already encode clinically meaningful lesion information such as size, color, border irregularity, and asymmetry.
- The image branch is a CNN trained from scratch, so it has to learn useful visual features from raw pixels under extreme class imbalance.
- Because one branch is easier and stronger, the tabular branch likely dominates.
- The experiment tests what happens when we change the optimizer assigned to each branch while keeping everything else fixed.

The safest scientific wording:

> **The results support the interpretation that branch-wise optimizer assignment changes training dynamics, while final test discrimination is mostly bounded by the dominant tabular modality.**

Avoid saying:

- “This fully proves gradient starvation.”
- “My method is definitely better than all baselines.”
- “This is a clinical-ready cancer detector.”

Say instead:

- “This is a controlled exploratory study.”
- “The results are consistent with modality dominance.”
- “The asymmetric design gives the best validation behavior and favorable optimization dynamics.”
- “Kaggle confirms that the pipeline can produce an external submission, but the scientific focus is the controlled optimizer study.”

---

# 1. Recommended 10-Minute Timing

| Slide | Topic | Suggested time |
|---|---:|---:|
| 1 | Title | 20 sec |
| 2 | Main thesis | 35 sec |
| 3 | Research gap | 45 sec |
| 4 | Kaggle / dataset | 60 sec |
| 5 | Method scope | 45 sec |
| 6 | Modality asymmetry | 60 sec |
| 7 | Literature map | 60 sec |
| 8 | Architecture | 75 sec |
| 9 | Optimizer experiments | 75 sec |
| 10 | Metrics and diagnostics | 70 sec |
| 11 | Training dynamics figure | 85 sec |
| 12 | Results table | 80 sec |
| 13 | Kaggle evidence | 35 sec |
| 14 | Threshold / confusion matrix | 45 sec |
| 15 | Conclusion | 70 sec |
| 16 | Q&A preparation | optional / backup |
| 17 | Literature backup | optional / backup |
| 18 | Thank you | 10 sec |

This is more than 10 minutes if you read everything. For a real 10-minute talk, use the **main script**. Use the **extra explanation** only when the professor asks.

---

# 2. Slide-by-Slide Speech Script

---

## Slide 1 — Title

### What this slide is doing
This slide introduces the project title and makes clear that the work is about optimization dynamics in multimodal medical fusion.

### Main speech

“Hello professor. My project is titled **Optimizer Dynamics in Multimodal Late-Fusion Architectures**. The application is **skin cancer detection using the ISIC 2024 Skin Cancer Detection with 3D-TBP dataset**.

The main goal of this project is not simply to build the highest-scoring Kaggle model. Instead, I focus on a more controlled research question: **when a medical AI model uses both images and tabular metadata, should the optimizer be chosen globally for the whole model, or separately for each branch?**

So the project studies how different optimizer assignments affect training behavior, gradient balance, validation AUC, loss, and final test performance.”

### One-sentence version if you need to be faster

“My project studies whether optimizer choice should be a branch-wise design decision in multimodal skin cancer detection, rather than one global hyperparameter.”

---

## Slide 2 — The Optimizer Is Not Only a Hyperparameter

### What this slide is doing
This slide states the central thesis.

### Main speech

“The key argument of the project is this: **the optimizer is not only a hyperparameter**. In multimodal learning, it can become a **branch-wise design decision**.

Normally, in many deep learning projects, we choose Adam or AdamW for the whole model and then tune the learning rate. But in a multimodal model, the image branch and the tabular branch may have completely different learning difficulties.

For example, in this project, the image branch receives raw image pixels and has to learn visual features from scratch. The tabular branch receives engineered metadata features that already summarize clinically meaningful lesion properties. So these branches do not present the same optimization problem.

My question is: **if these branches are different, why should they necessarily use the same optimizer?**

This is why I study branch-wise optimization.”

### Simple analogy

“Imagine two students preparing for the same exam. One student already has organized notes, and the other starts from raw books. Giving them exactly the same study method may not be optimal. In my project, the tabular branch is like the student with organized notes, while the image branch is like the student who must learn from raw material.”

---

## Slide 3 — Research Gap: What Practitioners Do vs. What Theory Explains

### What this slide is doing
This slide explains why the project matters.

### Main speech

“In medical imaging competitions and real systems, practitioners often use engineering techniques such as separate image and tabular branches, different learning rates, different encoders, and ensemble stacking.

These choices show that practitioners already feel that different modalities need different treatment. However, the theoretical explanation is often missing. Optimizer choice is usually treated as something to tune, not as something to reason about.

The literature on **modality competition** and **gradient starvation** shows that when multiple modalities are trained together, the easier or stronger modality can dominate the learning signal. This means that simply adding another modality does not guarantee that the model actually learns from it.

So my research gap is narrow and controlled:

> **What changes when only the optimizer assignment per branch changes, while the data, architecture, loss, seed, split, batch size, and epochs stay fixed?**

This allows me to study optimizer effects more cleanly.”

### Key phrase to remember

> “The independent variable is optimizer assignment. Everything else is controlled.”

### If professor asks “Why is this a research problem?”

“Because multimodal fusion is often treated as an architectural problem, but optimization can decide whether each branch actually learns. So the optimizer is part of the fusion behavior, not just a training detail.”

---

## Slide 4 — ISIC 2024 Skin Cancer Detection with 3D-TBP

### What this slide is doing
This is the dataset and Kaggle competition overview.

### Main speech

“The dataset comes from the **ISIC 2024 Skin Cancer Detection with 3D-TBP competition**. The task is binary classification: for each lesion, predict whether it is **malignant** or **benign**.

The full training table has **401,059 rows**, but only **393 malignant cases**. That means the positive rate is only **0.098%**. So this is an extremely rare-positive medical problem.

The dataset contains two main types of information:

1. **Images**: non-dermoscopic lesion crops from 3D total-body photography.
2. **Metadata**: structured lesion descriptors and clinical fields.

The metadata is very important because the 3D-TBP descriptors include engineered information such as lesion size, color statistics, border irregularity, asymmetry, eccentricity, and spatial location. These are not random tabular features; they already encode medically meaningful signals.

Because the positive class is so rare, accuracy is not very useful. A model can predict every lesion as benign and still get very high accuracy. Therefore, the important metrics are ranking metrics such as AUC, average precision, and Kaggle pAUC.”

### Simple explanation of dataset terms

- **Benign:** not cancerous.
- **Malignant:** cancerous or clinically dangerous.
- **Positive case:** malignant lesion.
- **Negative case:** benign lesion.
- **Positive rate:** percentage of malignant cases in the dataset.
- **3D-TBP:** 3D Total Body Photography. It captures body-wide lesion information and produces structured descriptors.

### If professor asks “Why not use accuracy?”

“Because the dataset is extremely imbalanced. With only 0.098% positives in the full dataset, a model that predicts everything as benign can achieve very high accuracy but detect zero cancers. So accuracy can be misleading. Ranking-based metrics are more appropriate.”

---

## Slide 5 — Method Scope: Controlled Subset and Fixed Conditions

### What this slide is doing
This slide explains why you used a 50k subset and how you controlled the experiment.

### Main speech

“For the controlled experiment, I used a **50,000-row working subset**. Importantly, I kept **all 393 malignant cases** and sampled benign cases to reach 50,000 total rows. This increased the positive rate from 0.098% in the full data to about **0.79%** in the subset.

This was a deliberate design choice. The problem remains highly imbalanced, but the subset makes it computationally feasible to run four controlled optimizer experiments.

The split is **70/15/15** for train, validation, and test. All preprocessing statistics are fitted only on the training fold. Numeric features are median-imputed and standardized. Categorical features are one-hot encoded using a schema from the training fold.

The most important part is that I kept the experimental conditions fixed. The architecture, loss function, batch size, seed, split, and number of epochs are the same for all experiments. Only the optimizer assignment changes.

This is what makes the study controlled.”

### Why you did this

You can say:

“I used a subset not because the full dataset is unimportant, but because the research question is optimizer dynamics. I needed repeated comparable training runs where the optimizer assignment is isolated as the main variable.”

### If professor asks “Does subsetting change the real distribution?”

“Yes, it changes the prevalence from 0.098% to 0.79%, so the subset is not a perfect deployment distribution. But it still remains severely imbalanced, and it allows a controlled comparison while preserving all malignant cases.”

---

## Slide 6 — The Two Modalities Are Not Equally Easy to Learn

### What this slide is doing
This slide explains the central modality asymmetry.

### Main speech

“This slide is one of the most important slides in the presentation.

The model receives two inputs: an image crop and tabular metadata. But these two inputs are not equally easy to learn from.

The image branch receives raw pixels. It is a randomly initialized CNN. It has to learn useful visual patterns from scratch, under extreme class imbalance, with very few malignant examples.

The tabular branch receives engineered 3D-TBP descriptors. These include lesion size, color, border, asymmetry, location, and other structured features. These features are already closer to clinical reasoning. So the tabular branch starts from a much easier representation.

This creates the main hypothesis of the project: **the tabular branch is likely the dominant modality, and the image branch is relatively weak or effectively inert.**

In this context, optimizer assignment may change the training dynamics, but the final test discrimination may still be bounded by the dominant tabular signal.”

### Simple analogy

“Think of the image branch as trying to understand a disease from raw photographs, while the tabular branch receives a prepared medical checklist. The checklist is easier for a model to use quickly.”

### Important phrasing

Say:

> “The image branch is not useless, but in this controlled setting it is harder to train and likely contributes less than the engineered tabular descriptors.”

Avoid saying:

> “The image branch has no value in general.”

Because a pretrained stronger image model could be useful.

---

## Slide 7 — Literature Map: Four Streams Combined

### What this slide is doing
This slide shows academic grounding.

### Main speech

“The literature review combines four streams.

First, I review the first-order optimization lineage: gradient descent, stochastic gradient descent, momentum, Nesterov acceleration, AdaGrad, RMSprop, Adam, and AdamW. The important question is not only their update formulas, but how they change the **effective learning rate** of each parameter.

Second, I cover multimodal fusion. My model uses **late fusion**, meaning the image and tabular branches first learn separate representations, then those representations are concatenated and passed to a fusion head.

Third, I connect this to modality competition and gradient starvation. These papers show that when modalities are trained together, the easier modality can dominate and the harder modality can receive weaker useful learning signal.

Fourth, I connect this to dermatology AI: from early CNN melanoma classifiers to ISIC challenge datasets and finally the SLICE-3D / ISIC 2024 setting.

My study is positioned as an optimizer-only intervention. Instead of immediately using heavier methods like Gradient Blending or OGM-GE, I first ask whether changing optimizer assignment alone meaningfully changes training behavior.”

### Simple explanation of mitigation methods

Use this if asked, or if you have time:

- **Gradient Blending:** balances modality losses based on which modality is overfitting or generalizing better.
- **OGM-GE:** observes which modality contributes more and dynamically reduces or increases gradients to rebalance learning.
- **AGM:** adaptively changes gradients so that weaker modalities are not ignored.
- **CGGM:** uses classifier guidance and considers not only gradient size but also gradient direction.
- **MMPareto:** treats multimodal learning as a multi-objective problem, where each modality should be improved without hurting the others too much.

### Analogy for mitigation methods

“These methods are like a teacher managing a group project. If one student dominates the work, the teacher adjusts the roles so that other students also contribute. My project asks a simpler first question: before using those stronger balancing methods, what happens if we only change the optimizer assigned to each branch?”

---

## Slide 8 — Late-Fusion Architecture

### What this slide is doing
This slide explains the model architecture in detail.

### Main speech

“The architecture is a Y-shaped late-fusion model.

The first input is the image crop, resized to **224 by 224 RGB**. It goes into a CNN image branch. This branch has four convolutional blocks and outputs a **256-dimensional image embedding**.

The second input is a **63-dimensional tabular vector**. It goes into an MLP tabular branch with BatchNorm and dropout, and this also outputs a **256-dimensional tabular embedding**.

Then I concatenate the two embeddings. So 256 plus 256 gives a 512-dimensional fused representation. The fusion head maps this representation to a hidden layer and then to one final value called a **logit**. After sigmoid, the logit becomes a probability-like malignant score.

The parameter counts are also important:

- Vision branch: **454,688 parameters**
- Tabular branch: **58,240 parameters**
- Fusion head: **65,793 parameters**
- Total: **578,721 parameters**

This architecture was chosen because it gives separate parameter groups:

- `vision_params()`
- `tabular_params()`
- `fusion_params()`

That makes branch-wise optimizer assignment possible. In other words, I can assign SGD+NAG to the image branch and AdamW to the tabular and fusion branches without changing the architecture.”

### Explain each architecture term simply

- **CNN:** A neural network designed for images. It learns visual patterns such as edges, colors, shapes, and texture.
- **MLP:** A standard feed-forward neural network for vector data, useful for tabular features.
- **Embedding:** A compressed learned representation. Here, both image and tabular information are converted into 256-number summaries.
- **Late fusion:** Combine modalities after each modality has its own encoder. Here, the model first processes image and metadata separately, then concatenates their embeddings.
- **Fusion head:** The final part of the network that combines both embeddings and predicts the output.
- **Logit:** The raw output before sigmoid. It is not yet a probability.
- **Sigmoid:** Converts the logit into a value between 0 and 1.

### How to explain why late fusion was chosen

“Late fusion is suitable here because image and tabular data are very different types of information. Processing them separately first avoids forcing raw pixels and structured metadata into the same representation too early. More importantly for this project, late fusion gives separate branches, which makes branch-wise optimizer assignment possible.”

---

## Slide 9 — Optimizer Design: Four Configurations

### What this slide is doing
This slide explains the four experiments.

### Main speech

“I tested four optimizer configurations. These are not random experiments; they form a controlled progression.
I designed the experiments as a controlled comparison.
The architecture, dataset split, loss function, batch size, number of epochs, and seed are kept fixed.
The only thing that changes is the optimizer assignment.

**Experiment 1 is Uniform Adam.** Adam is applied everywhere. This is the naive global baseline. It represents the common practice of using one optimizer for the whole model. Adam is one of the most common adaptive optimizers.

Adam combines two ideas:

Momentum: remembers average gradient direction.
Adaptive scaling: remembers average squared gradients.

So Adam asks:

“What direction have gradients been moving recently?”
and
“How large are the gradients for each parameter?”

Then it adjusts updates separately for each parameter.

Adam is very popular because it usually trains fast and works well without too much tuning.

But in multimodal learning, Adam can have an issue:

If one branch produces stronger or easier gradients, Adam may allow that branch to dominate the optimization process.

In my case, the tabular branch has engineered features. It is easier to learn. If Adam is applied everywhere, the tabular branch may set the pace of training.

That is why Uniform Adam is my baseline.

It represents the common simple choice:

“Use Adam for the whole model.”

Uniform Adam achieved very strong test AUC.
This suggests that the model can rank malignant and benign lesions well.

But its training diagnostics show that the tabular branch receives strong optimization signal.

So the result says:

Adam is a strong baseline, but it may allow the dominant tabular branch to control the training dynamics.

**Experiment 2 is Decoupled Learning Rates.** It still uses the Adam family, but with different learning rates for different branches. This tests whether changing learning rates alone is enough to rebalance the model.

**Experiment 3 is the proposed asymmetric optimizer design.** In my project, I used SGD with Nesterov acceleration for the image branch because the image branch is a randomly initialized CNN. It needs sustained representation learning from raw pixels. NAG gives it stable momentum-based learning without shrinking its effective step size too early.
I use SGD with Nesterov acceleration for the image branch, and AdamW for the tabular and fusion branches. The motivation is optimizer–landscape matching. The image branch is a randomly initialized CNN, so it may benefit from sustained momentum-based updates. The tabular and fusion branches operate on standardized dense features, so AdamW is suitable because it adapts per-parameter learning rates and uses decoupled weight decay.

**Experiment 4 is AdaGrad on the vision branch.** 
AdaGrad accumulates squared gradients, so the effective learning rate keeps decreasing over time.
This can be good for sparse data, such as text features or rare features, because rare parameters can still get useful updates.

But for deep image networks, this can be a problem.

Why?

Because a CNN trained from scratch needs continuous learning.
If AdaGrad shrinks the image branch learning rate too early, the branch may stop improving before it has learned strong features.

That is why I used AdaGrad on the vision branch as a negative control.

Meaning:

I intentionally tested an optimizer that should be less suitable for the image branch, to see whether weakening the image branch changes final performance.

The interesting result is that it did not severely damage test AUC. This supports the interpretation that the tabular branch dominates final discrimination.

This is a negative control. AdaGrad accumulates squared gradients, so its effective learning rate decreases over time. This is expected to be a poor choice for a branch that needs sustained representation learning from raw pixels.

The key point is: only optimizer assignment changes. Everything else stays fixed.”

8. Full presentation-ready speech for this section

You can say this almost directly:

In this project, I did not treat optimizer choice as a single global hyperparameter. The reason is that my model is multimodal. It has an image branch and a tabular branch, and these branches do not learn in the same way. The image branch receives raw pixels and uses a CNN trained from scratch, so it has to learn visual representations gradually. The tabular branch receives engineered 3D-TBP descriptors, such as lesion size, color statistics, border irregularity, asymmetry, and anatomical location. These features are already clinically meaningful, so the tabular branch is likely easier to optimize.

Therefore, I designed four optimizer experiments. In Experiment 1, I used Adam everywhere. This is the naive global baseline and represents the common practice of applying one optimizer to the whole model. Adam is adaptive and usually trains quickly, but in this setting it may allow the easier tabular branch to dominate the optimization process.

In Experiment 2, I kept the Adam family but used different learning rates for different branches. This tests whether learning-rate decoupling alone is enough to rebalance the model. The result was the weakest among the four, which suggests that simply changing step size is not enough. The optimizer family and the branch learning geometry also matter.

In Experiment 3, I used my proposed asymmetric design. I assigned SGD with Nesterov acceleration to the image branch and AdamW to the tabular and fusion branches. The motivation is optimizer–landscape matching. The CNN branch is randomly initialized and needs sustained momentum-based updates, while the tabular and fusion branches operate on standardized dense features and benefit from AdamW’s adaptive per-parameter learning and decoupled weight decay. This configuration achieved the best validation AUC and the lowest test loss, which supports the idea that branch-wise optimizer assignment is a meaningful design variable.
Why I chose AdamW for tabular and fusion branches

The tabular branch receives structured features.

These features are already meaningful:

lesion size,
border irregularity,
color statistics,
asymmetry,
anatomical site,
coordinates.

This branch does not need to discover low-level visual features from pixels.
It operates on standardized numerical and categorical features.

AdamW is suitable because:

it adapts learning rates for each parameter,
it works well on dense layers,
it uses decoupled weight decay,
it can efficiently optimize structured feature representations.
I am claiming that in this controlled setting, it gave the best validation behavior and showed that optimizer assignment changes multimodal training dynamics.

In Experiment 4, I used AdaGrad on the vision branch and AdamW elsewhere. This was a negative control. AdaGrad continuously accumulates squared gradients, so its effective learning rate decreases over time. This is not ideal for a randomly initialized image branch because the image branch needs sustained representation learning. Interestingly, this configuration still achieved near-comparable test AUC. I interpret this as evidence that final discrimination is mainly driven by the tabular branch. If weakening the image optimizer does not strongly reduce test AUC, then the image branch is probably not the main source of predictive power in this setup.

What I did

I used:

AdaGrad for the image branch,
AdamW for the tabular and fusion branches.
Why I chose it

This is a negative control.

A negative control is an experiment that is expected to behave worse or stress-test the hypothesis.

I selected AdaGrad for the vision branch because AdaGrad continuously shrinks effective learning rates.

That is not ideal for a randomly initialized CNN.

The image branch needs sustained updates.
AdaGrad may reduce its update size too early.

It tests:

If I weaken the vision optimizer, does final performance collapse?

The answer was: not much.

How to interpret the result

AdaGrad-on-vision still achieved near-comparable test AUC.

This is actually meaningful.

It suggests:

The image branch is not the main driver of final discrimination.
The tabular branch is likely carrying most of the predictive signal.

So the negative control supports the dominant-tabular-modality interpretation

If damaging the image branch does not strongly damage test AUC, then the final prediction is probably not relying heavily on the image branch.
This is consistent with the idea that engineered 3D-TBP metadata dominates the task.

This is why I report several metrics and diagnostics. Validation AUC is used for checkpoint selection. Test AUC measures held-out ranking performance. Average Precision is important because malignant cases are rare. Test loss shows behavior with respect to the training objective. The confusion matrix at threshold 0.5 shows default threshold behavior, but because the dataset is extremely imbalanced, 0.5 is not a clinically meaningful threshold. Gradient ratio tells me which branch receives stronger optimization pressure. BatchNorm drift tells me how much the internal image-branch statistics move during training. Wall time shows computational cost. Finally, Kaggle pAUC gives external evidence that the pipeline can generate valid competition submissions, although the main scientific contribution is the controlled optimizer-dynamics study, not leaderboard maximization.
### Simple optimizer explanations

- **SGD:** Updates parameters using gradients from mini-batches. Simple and often good for image models.
- **Momentum:** Adds memory of previous gradient direction, like rolling a ball downhill.
- **Nesterov acceleration / NAG:** A smarter momentum method that looks ahead before correcting direction.
- **AdaGrad:** Adapts each parameter’s learning rate but keeps shrinking it over time. Good for sparse features, but can stop learning too early in deep networks.
- **Adam:** Adaptive optimizer using moving averages of gradients and squared gradients.
- **AdamW:** Adam with decoupled weight decay, often more stable for modern deep learning.
- **Learning rate:** Step size of the optimizer.
- **Weight decay:** Regularization that discourages overly large weights.

### Strong explanation of why asymmetric design makes sense

“The image branch and tabular branch have different optimization geometries. A CNN from scratch needs stable directional progress. A tabular MLP on standardized features benefits from adaptive per-parameter scaling. So the asymmetric design is not arbitrary; it matches optimizer behavior to branch difficulty.”

---

## Slide 10 — Metrics and Diagnostics

### What this slide is doing
This slide explains why you used multiple outputs.

### Main speech

“I did not only look at final AUC, because one metric is not enough to understand training dynamics.

**Validation AUC** is used to select the best checkpoint and compare training behavior during training.

**Test AUC** measures threshold-free ranking performance on held-out data.

**Average Precision** is important because this is a rare-positive problem. It focuses more on performance for the positive class in a precision–recall sense.

**Test loss** shows how the model behaves with respect to the training objective and confidence.

**Confusion matrix at threshold 0.5** shows the default threshold behavior, but it should not be treated as final clinical utility.

**Gradient ratio** compares the aggregate gradient signal between the tabular and image branches. It helps answer which branch is receiving stronger optimization pressure.

**BatchNorm drift** tracks how the internal image-branch statistics move during training.

**Wall time** shows computational cost.

**Kaggle pAUC** gives external competition evidence, but it is not directly the same as internal full AUC.

The main idea is: final scores tell me what happened, but diagnostics help explain why it happened.”

### Explain the table of metrics clearly

| Metric / diagnostic | Simple meaning | How you read it |
|---|---|---|
| Validation AUC | Ranking quality on validation data | Higher is better; used for checkpoint selection |
| Test AUC | Ranking quality on unseen test data | Higher is better; threshold-free |
| Average Precision | Precision–recall performance under imbalance | Higher is better, especially when positives are rare |
| Test loss | Objective value and confidence behavior | Lower is usually better, but interpret with metrics |
| Confusion matrix at 0.5 | Predictions using default threshold | Useful warning, not final clinical threshold |
| Gradient ratio | Tabular gradient strength divided by image gradient strength | High value suggests tabular branch dominates optimization signal |
| BatchNorm drift | Movement of image branch internal normalization statistics | Shows image branch internal dynamics |
| Wall time | Training cost | Lower is faster; used for practical comparison |
| Kaggle pAUC | External competition metric | Good for external evidence, not same as full AUC |

### Important concept: AUC vs accuracy

“Accuracy asks: how many labels did I classify correctly at a chosen threshold? AUC asks: does the model rank malignant lesions above benign lesions? In rare cancer detection, ranking is often more informative than raw accuracy.”

---

## Slide 11 — Training Dynamics Figure

### What this slide is doing
This is the most technical slide. You must explain how to read the figure.

### Main speech

“This slide shows the training dynamics across the four optimizer configurations. It is important because the project is about dynamics, not only final leaderboard score.

Let me explain how to read it.

The first panel shows **validation AUC over epochs**. The asymmetric optimizer reaches the best validation AUC, around **0.8966**. Uniform Adam is close, AdaGrad-on-vision is also close, and decoupled learning rate is clearly weaker.

The second panel shows **training loss**. The asymmetric configuration achieves the strongest loss behavior, meaning it optimizes the objective more favorably.

The third panel shows the **gradient ratio**, tabular gradient divided by image gradient. This tells us whether the tabular branch or image branch receives stronger aggregate learning signal. When the ratio is high, the tabular branch is dominating the optimization signal.

The fourth and fifth panels show **per-branch gradient norms**. These help us see whether the image and tabular branches are actually receiving useful gradient pressure.

The BatchNorm drift panel shows that internal image statistics move differently depending on optimizer choice. This matters because even if AUC looks similar, the internal training trajectory is not the same.

The bar chart summarizes best validation AUC, and the wall-time chart shows that the experiments are computationally comparable.

The main reading is this: **optimizer choice changes the trajectory clearly.** The asymmetric configuration gives the best validation AUC and favorable loss behavior. But final test AUC remains comparable between strong configurations because the tabular descriptors likely dominate the discrimination ceiling.”

### How to read each part of Slide 11

#### 1. Validation AUC curve

- Look for the highest curve.
- Higher validation AUC means better ranking performance during training.
- Asymmetric reaches the best validation AUC.
- Decoupled LR is unstable and worse.

Say:

> “This shows that optimizer assignment affects validation behavior even under fixed architecture and data.”

#### 2. Training loss curve

- Lower loss means the model is optimizing the objective better.
- Asymmetric has strong loss behavior.
- AUC and loss are not identical; AUC is ranking, loss is objective confidence.

Say:

> “The asymmetric run is not only ranking well on validation; it also optimizes the loss favorably.”

#### 3. Gradient ratio curve

- Formula: `ρ = G_tab / G_img`
- If ρ is high, tabular gradients are stronger than image gradients.
- This supports the idea that tabular branch dominates optimization signal.

Say:

> “This diagnostic directly connects to modality imbalance. It shows how much stronger the tabular branch signal is compared with the image branch.”

#### 4. Vision and tabular gradient norm panels

- These show each branch separately.
- They help explain whether the model is actually learning through both branches or mainly one branch.

Say:

> “These panels show that optimizer choice does not only change the final score; it changes how each branch receives learning pressure.”

#### 5. BatchNorm drift

- BatchNorm stores running mean and variance during CNN training.
- Drift means these internal statistics are changing.
- Different drift patterns mean the image branch internal representation evolves differently under different optimizers.

Say:

> “BatchNorm drift is useful because the image branch may internally move even when final test AUC is dominated by tabular metadata.”

#### 6. Best validation AUC bar chart

- Asymmetric is best on validation.
- This is the primary positive result for the proposed optimizer design.

#### 7. Wall time

- Similar wall time means comparison is fair computationally.
- Differences in behavior are not simply because one experiment trained much longer.

### One-sentence summary for Slide 11

> “This figure shows that optimizer assignment changes the training path, even when final test discrimination is bounded by the dominant tabular branch.”

---

## Slide 12 — Results Table

### What this slide is doing
This slide reports the actual numerical results.

### Main speech

“This table summarizes the four experiments.

Uniform Adam achieved **0.8873 validation AUC**, **0.9400 test AUC**, **0.2461 average precision**, and **0.0094 test loss**.

The decoupled learning-rate configuration achieved **0.8092 validation AUC**, **0.8705 test AUC**, **0.1215 average precision**, and **0.0129 test loss**. This is clearly the weakest configuration, suggesting that learning-rate decoupling alone is not enough and can even harm performance.

The asymmetric optimizer achieved the best validation AUC, **0.8966**, with **0.9393 test AUC**, **0.2430 average precision**, and the lowest reported test loss, **0.0091**. This supports the idea that matching the optimizer to the branch geometry improves the training behavior.

AdaGrad-on-vision achieved **0.8914 validation AUC**, **0.9333 test AUC**, **0.1831 average precision**, and **0.0079 test loss**. Since AdaGrad was expected to be weak for the image branch, its comparable performance supports the dominant-tabular interpretation: if the image branch is already weak or inert, changing its optimizer may not greatly reduce test discrimination.

So the results tell a nuanced story. The asymmetric optimizer gives the best validation behavior and strong optimization dynamics. But the strong configurations have similar test AUC, meaning final discrimination is likely bounded by the tabular descriptors.”

### How to explain each column

#### Validation AUC

“This is the metric used to choose the best checkpoint during training. The asymmetric configuration is best here. That supports the proposed optimizer design.”

#### Test AUC

“This is the ranking performance on held-out test data. Uniform Adam and asymmetric are almost the same here. I interpret this not as failure, but as evidence that final discrimination is dominated by the tabular branch.”

#### Test AP / Average Precision

“Average Precision matters because positives are rare. Uniform Adam and asymmetric are close. Decoupled LR is clearly worse. AdaGrad is lower than the two strongest configurations.”

#### Test loss

“Loss shows objective behavior. The asymmetric design has strong loss behavior and lowest reported test loss among the main comparable configurations.”

### Key interpretation

Say this clearly:

> “The table does not say that asymmetric optimization magically solves modality imbalance. It says that asymmetric optimization improves validation behavior and training dynamics, while final test discrimination remains limited by the dominant tabular modality.”

### What this proves in project scope

- Optimizer assignment matters for training behavior.
- The asymmetric design is the best validation configuration.
- Test AUC similarity supports tabular dominance.
- Learning-rate decoupling alone is insufficient.
- AdaGrad result supports the inert-image interpretation.

---

## Slide 13 — Kaggle Evidence

### What this slide is doing
This slide explains external submission evidence.

### Main speech

“This slide shows the Kaggle submission evidence. The public and private Kaggle scores are both **0.02000**.

It is important to explain this correctly. Kaggle uses a specific **partial AUC**, or pAUC, in a clinically high-sensitivity region. This is not directly comparable to my internal full AUC values.

The Kaggle score is not presented as a leaderboard-optimized result. I did not build a large ensemble, use pretrained image encoders, or tune extensively for Kaggle. The purpose of this project is a controlled internal optimizer study.

So the Kaggle result confirms that the pipeline can produce an external submission, but the scientific contribution is the controlled comparison of optimizer dynamics.”

### Simple explanation of pAUC

“Full AUC evaluates ranking across all possible thresholds. Partial AUC evaluates ranking only in a specific threshold region. In medical screening, the high-sensitivity region is important because missing malignant cases is costly.”

### What to say if professor asks “Why is Kaggle score low?”

“Because the model is a controlled prototype, not a leaderboard solution. Kaggle top systems usually use stronger pretraining, larger ensembles, more advanced feature engineering, and optimized thresholding. My focus is not maximum score; it is isolating optimizer assignment under fixed conditions.”

---

## Slide 14 — High AUC Does Not Mean a Ready Clinical Classifier

### What this slide is doing
This slide explains the confusion matrix and threshold issue.

### Main speech

“This slide is about an important medical AI point: high AUC does not automatically mean a ready clinical classifier.

At the default threshold of 0.5, all four models predict every test example as benign. The confusion matrix is all-negative: all negatives are classified as negative, but all positives are missed.

This sounds bad, but it does not contradict high AUC. AUC measures ranking. It asks whether malignant examples receive higher scores than benign examples. The 0.5 confusion matrix asks whether the predicted score crosses one fixed threshold.

Because the positive rate is extremely low and focal loss was used, the model can learn useful ranking without pushing probabilities above 0.5.

In a real medical system, we would not use 0.5 automatically. We would choose a threshold on validation data to satisfy a target sensitivity, for example 90% or 95% sensitivity, and then report specificity, precision, recall, and partial AUC at that operating point.

So the correct interpretation is: these are ranking models, not deployment-ready calibrated classifiers.”

### Explain key terms

- **Threshold:** The cutoff used to turn probability score into class label.
- **Sensitivity / recall:** Of all malignant cases, how many did we catch?
- **Specificity:** Of all benign cases, how many did we correctly reject?
- **Precision:** Of all predicted malignant cases, how many were actually malignant?
- **Calibration:** Whether predicted probabilities match real-world probabilities.

### Good defense sentence

> “I report the 0.5 confusion matrix not as the final clinical decision rule, but as a warning that threshold selection and calibration are necessary future steps.”

---

## Slide 15 — Conclusion: What the Project Actually Proves

### What this slide is doing
This slide summarizes your claims.

### Main speech

“To conclude, the project supports five main claims.

**First**, optimizer assignment changes multimodal training dynamics. The validation curves, gradient ratios, loss behavior, and BatchNorm drift are different across configurations. So optimizer choice should not be treated only as one global hyperparameter.

**Second**, the asymmetric design is principled and useful. SGD with Nesterov acceleration supports sustained CNN learning, while AdamW is suitable for standardized tabular and fusion layers. This configuration achieved the best validation AUC and strong loss behavior.

**Third**, final test discrimination is bounded by modality dominance. Uniform Adam and asymmetric optimization have comparable test AUC, and AdaGrad-on-vision remains close. This suggests that engineered tabular descriptors carry most of the final discrimination in this controlled setup.

**Fourth**, optimizer-only intervention is not enough to fully rescue the image branch. If the image branch is weak because it is trained from scratch under extreme imbalance, then representation-level improvements such as pretrained encoders, image-only baselines, auxiliary losses, or gradient balancing methods are needed.

**Fifth**, the Kaggle result confirms prototype submission capability, but it is not the main scientific claim.

The final takeaway is: **branch-wise optimization should be reasoned about per modality, but representation-level imbalance cannot be solved by optimizer choice alone.**”

### Final defense line

“I controlled the system to study optimizer effects. The main evidence is not a single leaderboard number; it is the consistent change in training dynamics under fixed architecture, data, loss, and seed.”

---

## Slide 16 — Likely Professor Questions

### What this slide is doing
Backup slide. Use only if questions start.

### Ready answers

#### Q1. Why not optimize only Kaggle score?

“Because the scientific aim is controlled optimizer dynamics, not leaderboard engineering. A leaderboard model would require ensembling, stronger pretrained backbones, extensive feature engineering, and threshold optimization. That would make it harder to isolate optimizer effects.”

#### Q2. Why use a 50k subset?

“To preserve all positives while making four controlled training runs feasible. The subset still remains severely imbalanced, so the main difficulty remains.”

#### Q3. Why use asymmetric optimizer?

“Because each branch has a different optimization landscape. The CNN image branch learns from raw pixels and needs sustained updates; the tabular branch learns from standardized engineered features and benefits from AdamW-style adaptive scaling.”

#### Q4. Why are test AUCs similar?

“Because the tabular branch likely dominates final discrimination. Changing the image optimizer changes training dynamics but has limited effect on the final ceiling if the image branch contributes weakly.”

#### Q5. What would make the paper stronger?

“Multi-seed confidence intervals, patient-level split, image-only and tabular-only baselines, pretrained image encoder, and gradient balancing methods such as OGM-GE or Gradient Blending.”

---

## Slide 17 — Backup: Core Papers Behind the Framing

### What this slide is doing
This is for literature defense only.

### Main speech if needed

“The literature support comes from three areas.

First, optimization theory: gradient descent, SGD, momentum, Nesterov acceleration, AdaGrad, Adam, and AdamW explain how different optimizers shape effective step sizes and convergence behavior.

Second, multimodal imbalance: studies on gradient starvation, modality competition, Gradient Blending, OGM-GE, AGM, CGGM, and MMPareto show that modalities can compete and require balancing.

Third, dermatology AI: the ISIC challenge series and SLICE-3D dataset show the importance of skin lesion classification and metadata-image fusion.

My study connects these by testing an optimizer-only intervention in a controlled late-fusion skin cancer setting.”

---

## Slide 18 — Thank You

### Main speech

“Thank you for listening. I am ready for your questions.”

---

# 3. Technical Glossary — Simple Explanations You Can Memorize

## Medical / Dataset Terms

### Benign
A benign lesion is not cancerous. In the dataset, benign is the negative class.

### Malignant
A malignant lesion is cancerous or clinically dangerous. In the dataset, malignant is the positive class.

### Positive class
The class we most care about detecting. Here, positive means malignant.

### Positive rate
The percentage of examples that are positive. In the full dataset, only 393 of 401,059 rows are malignant, so the positive rate is 0.098%.

### Class imbalance
One class is much more common than the other. Here, benign cases massively outnumber malignant cases. This makes accuracy misleading.

### ISIC 2024
A Kaggle competition for skin cancer detection using 3D total-body photography images and metadata.

### 3D-TBP
3D Total Body Photography. It provides lesion images and structured descriptors about lesions.

### Engineered descriptors
Features that are already computed from the lesion, such as size, color statistics, border irregularity, asymmetry, and location. They are easier for tabular models to use than raw pixels.

---

## Model Terms

### CNN — Convolutional Neural Network
A neural network designed for images. It scans the image with filters and learns visual patterns like edges, shapes, colors, and textures.

Simple analogy: a CNN is like a visual microscope that learns which patterns matter.

### MLP — Multilayer Perceptron
A standard feed-forward neural network for vector data. It is suitable for tabular features.

Simple analogy: an MLP is like a decision system that combines structured columns of information.

### Branch
A separate part of the model that processes one modality. In this project, there is an image branch and a tabular branch.

### Modality
A type of data. Image is one modality. Tabular metadata is another modality.

### Late fusion
A multimodal design where each modality is processed separately first, then their learned representations are combined near the end.

Simple analogy: two specialists separately analyze the same patient, then combine their opinions at the final decision stage.

### Embedding
A learned vector representation. In this project, each branch creates a 256-dimensional embedding.

### Fusion head
The final network component that combines image and tabular embeddings and produces the final output.

### Logit
The raw model output before sigmoid. It can be any real number.

### Sigmoid
A function that turns a logit into a value between 0 and 1.

---

## Optimization Terms

### Hyperparameter
A setting chosen before training, such as learning rate, optimizer type, batch size, or weight decay.

### Optimizer
The algorithm that updates model parameters during training.

### Gradient
The direction that tells each parameter how to change to reduce the loss.

Simple analogy: if loss is a mountain landscape, the gradient tells you the downhill direction.

### Learning rate
The step size of the optimizer.

Too small: training is slow.  
Too large: training may become unstable.

### Weight decay
A regularization method that discourages very large weights and can improve generalization.

### SGD
Stochastic Gradient Descent. A simple optimizer that updates parameters using mini-batch gradients.

### Momentum
A method that remembers previous gradient directions to move more smoothly.

Analogy: a ball rolling downhill builds velocity.

### Nesterov acceleration / NAG
A momentum method that looks ahead before calculating the correction. It can produce more stable accelerated updates.

### AdaGrad
An adaptive optimizer that decreases the effective learning rate for parameters that receive many gradients. It can be useful for sparse data but may shrink learning too much in deep networks.

### RMSprop
An adaptive method that uses a moving average of squared gradients instead of accumulating forever like AdaGrad.

### Adam
An adaptive optimizer that tracks both gradient momentum and squared-gradient statistics.

### AdamW
A version of Adam with decoupled weight decay. Often better for modern deep learning because regularization is handled more cleanly.

### Effective learning rate
The actual update size applied to a parameter after optimizer adaptation. Adam, AdamW, AdaGrad, and RMSprop all change effective learning rates per parameter.

---

## Multimodal Learning Terms

### Modality competition
When multiple modalities are trained together, one modality may dominate the learning process.

### Gradient starvation
A phenomenon where one branch receives weak or less useful learning signal because another easier branch dominates the loss reduction.

Simple analogy: in a group project, one strong student does everything, so the others do not learn.

### Gradient imbalance
The gradient signal is not evenly distributed across branches. One branch may receive much stronger updates than another.

### Dominant modality
The modality that carries most of the predictive signal. In this project, the tabular branch is likely dominant.

### Inert image branch
This does not mean images are useless in general. It means that in this controlled setup, the from-scratch image branch likely contributes little to final discrimination compared with tabular descriptors.

---

## Metric Terms

### Accuracy
Percentage of correct predictions at a fixed threshold. Not reliable under extreme imbalance.

Example: If 99.9% of lesions are benign, predicting everything benign gives very high accuracy but catches no cancer.

### AUC
Area Under the ROC Curve. It measures ranking quality across thresholds. Higher AUC means malignant examples are generally ranked above benign examples.

### Validation AUC
AUC on validation data. Used to select the best checkpoint and compare training behavior.

### Test AUC
AUC on held-out test data. Used to estimate final generalization.

### Average Precision / AP
Area under the precision–recall curve. It is especially useful when positives are rare.

### Loss
The objective the model minimizes during training. Lower loss usually means the model fits the objective better, but it must be interpreted together with AUC/AP.

### Confusion matrix
A table showing true positives, false positives, true negatives, and false negatives at a chosen threshold.

### Threshold
The cutoff for turning a probability score into a class label. Default is often 0.5, but medical problems usually need custom thresholds.

### Kaggle pAUC
Partial AUC used by Kaggle. It evaluates performance in a specific clinically important region, not across all thresholds like full AUC.

---

# 4. Mitigation Methods — Simple Explanation Table

| Method | Main idea | Simple analogy | How it relates to this project |
|---|---|---|---|
| Gradient Blending | Balance modality losses based on overfitting/generalization behavior | Give more attention to the student who generalizes better, not just who learns fastest | Future work after optimizer-only study |
| OGM-GE | Dynamically modulate gradients using modality contribution discrepancy | If one branch speaks too loudly, lower its volume and amplify the other | Directly targets modality imbalance |
| AGM | Adaptively modulate gradients to improve multimodal balance | Continuously adjust how much each branch is allowed to learn | Stronger intervention than changing optimizers only |
| CGGM | Use classifier guidance and consider gradient magnitude and direction | Not only how strong the push is, but whether it points in the useful direction | More detailed gradient-level balancing |
| MMPareto | Use unimodal assistance and Pareto-style multi-objective thinking | Improve each specialist without sacrificing the other | Useful when modalities have conflicting objectives |

### How to explain these methods in speech

“These methods are stronger than my optimizer-only intervention. They directly modify losses or gradients to rebalance modalities. My project tests the smaller and cleaner question first: what happens if we change only the optimizer assignment? The result motivates future work with these stronger methods.”

---

# 5. The Four Optimizer Experiments — Full Explanation

## Experiment 1 — Uniform Adam

### What it is
Adam is used for image branch, tabular branch, and fusion head.

### Why you included it
It is the natural baseline because many deep learning projects use one optimizer globally.

### What it tests
Whether a single global adaptive optimizer is enough.

### Result interpretation
Uniform Adam has strong test AUC, but the diagnostics show tabular dominance. This means it can rank well, but does not necessarily balance branches.

---

## Experiment 2 — Decoupled Learning Rates

### What it is
Still uses Adam-family optimization, but different branches receive different learning rates.

### Why you included it
To test whether learning-rate changes alone can solve branch imbalance.

### Result interpretation
It performs worst. This suggests that simply changing learning rates is not enough. If the image branch needs sustained learning, reducing its learning rate can make the problem worse.

### Key phrase

> “Learning-rate decoupling alone is insufficient.”

---

## Experiment 3 — Asymmetric Optimization

### What it is
SGD + Nesterov acceleration for image branch; AdamW for tabular and fusion branches.

### Why you included it
It matches optimizer behavior to branch geometry.

### Why SGD+NAG for image
The image branch is a CNN trained from scratch. It needs stable and sustained directional updates. Momentum and Nesterov acceleration support this.

### Why AdamW for tabular/fusion
The tabular branch uses standardized engineered features and dense layers. AdamW adapts per-parameter learning rates and handles weight decay cleanly.

### Result interpretation
It gives the best validation AUC and strong loss behavior. This supports the idea that branch-wise optimizer assignment is meaningful.

---

## Experiment 4 — AdaGrad on Vision

### What it is
AdaGrad is used on the image branch; AdamW remains on tabular/fusion.

### Why you included it
It is a negative control. AdaGrad’s effective learning rate shrinks over time, which is expected to be bad for a from-scratch CNN.

### Result interpretation
It still performs close to the strong configurations. This supports the dominant-tabular explanation: if image contribution is already limited, weakening the image optimizer does not drastically reduce test AUC.

### Key phrase

> “The negative control did not collapse test AUC because the tabular branch likely carries the final discrimination.”

---

# 6. What the Project Supports / Proves Within Scope

Use the word **supports** more often than **proves**. But if the professor asks “what does this prove?”, say “within this controlled experimental scope, it supports the following claims.”

## Claim 1 — Optimizer choice is a branch-wise design variable

Changing the optimizer assigned to each branch changes validation behavior, loss curves, gradient diagnostics, and BatchNorm drift.

Meaning:

> In multimodal models, optimizer choice should not automatically be one global setting.

## Claim 2 — The asymmetric optimizer design is the best validation configuration

The SGD+NAG / AdamW configuration achieved:

- highest validation AUC,
- strong training behavior,
- favorable loss behavior.

Meaning:

> Matching optimizer family to branch geometry is a principled design choice.

## Claim 3 — The tabular branch likely dominates final discrimination

Uniform Adam and asymmetric optimization have comparable test AUC. AdaGrad-on-vision is also close.

Meaning:

> The engineered tabular descriptors likely define the final discrimination ceiling in this setup.

## Claim 4 — Learning-rate decoupling alone is insufficient

The decoupled LR experiment performs worst.

Meaning:

> Changing step sizes without considering optimizer family and branch learning geometry can harm training.

## Claim 5 — Kaggle score confirms prototype status, not leaderboard optimization

The Kaggle pAUC confirms that the pipeline can produce a valid external submission.

Meaning:

> The project is scientifically about controlled optimizer dynamics, not Kaggle leaderboard maximization.

---

# 7. One-Minute Final Summary You Can Memorize

“My project studies optimizer dynamics in a multimodal skin cancer detection model using the ISIC 2024 3D-TBP dataset. The key idea is that the image branch and tabular branch are not equally easy to train. The tabular branch receives engineered lesion descriptors such as size, border, color, asymmetry, and location, while the image branch is a randomly initialized CNN learning from raw pixels under severe class imbalance.

I used a late-fusion architecture so that image, tabular, and fusion parameters could receive separate optimizers. I compared four controlled configurations: Uniform Adam, decoupled learning rates, the proposed asymmetric SGD+NAG plus AdamW design, and AdaGrad-on-vision as a negative control. Everything else was fixed.

The asymmetric optimizer achieved the best validation AUC and strong loss behavior, showing that optimizer assignment changes training dynamics. At the same time, test AUC remained comparable between strong configurations, which supports the interpretation that engineered tabular metadata dominates final discrimination. Therefore, the main conclusion is that optimizer choice should be reasoned about branch-wise, but optimizer-only intervention is not enough to fully rescue an inert image branch. Future work should use multi-seed confidence intervals, patient-level splits, unimodal baselines, pretrained vision encoders, and gradient balancing methods.”

---

# 8. Very Short Defense Answers

## “What is your main contribution?”

“I isolate optimizer assignment as the independent variable in a multimodal late-fusion medical model and show that branch-wise optimizer choice changes training dynamics under modality asymmetry.”

## “Why does test AUC not improve more?”

“Because the engineered tabular descriptors likely dominate final discrimination. Optimizer changes affect training trajectory more than the final ceiling.”

## “Why is asymmetric optimizer still useful?”

“Because it gives the best validation AUC and favorable loss/gradient behavior, and it is a principled way to match optimizer behavior to branch geometry.”

## “Why not use a stronger image model?”

“That is future work. I intentionally used a controlled from-scratch branch to expose optimizer dynamics. A pretrained encoder would likely be necessary to test representation-level rescue.”

## “Why not trust 0.5 confusion matrix?”

“Because 0.5 is an arbitrary threshold under extreme imbalance. AUC measures ranking; deployment requires threshold selection for sensitivity.”

## “What would you do next?”

“Image-only and tabular-only baselines, multi-seed CIs, patient-grouped split, pretrained image encoder, and gradient balancing such as OGM-GE or Gradient Blending.”

---

# 9. Words to Use Carefully

| Avoid | Use instead |
|---|---|
| “My model solves skin cancer detection.” | “The model is a controlled prototype for optimizer dynamics.” |
| “I proved gradient starvation.” | “The results are consistent with modality dominance and gradient imbalance.” |
| “AdaGrad failed.” | “AdaGrad-on-vision supports the dominant-tabular interpretation.” |
| “Kaggle score is bad.” | “Kaggle score confirms external submission capability but was not leaderboard-optimized.” |
| “Image is useless.” | “In this controlled setup, the from-scratch image branch appears weak or effectively inert.” |
| “Asymmetric is absolutely best.” | “Asymmetric gives the best validation behavior and favorable training dynamics.” |

---

# 10. Final Presentation Mindset

Your strongest defense is not to oversell. The mature scientific position is:

> “I designed a controlled study. I kept the system fixed. I changed only optimizer assignment. I observed that optimizer assignment changes training dynamics. I also observed that final test discrimination stays comparable because the engineered tabular modality likely dominates. Therefore, the work supports branch-wise optimizer reasoning and motivates stronger representation-level or gradient-balancing methods.”

That is clear, honest, and defensible.
