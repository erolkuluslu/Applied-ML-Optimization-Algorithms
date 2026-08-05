# Project Journey Notes

These notes explain the development of the project outside the formal paper. The paper itself is written as one coherent research study, but the actual engineering process developed step by step.

## 1. Initial controlled optimizer-dynamics notebook

The first notebook built the central idea of the project: instead of only reporting final performance, it inspected how a multimodal late-fusion model learns internally. The model used an image branch, a tabular branch, and a fusion head. The key diagnostic idea was to expose parameter groups and measure branch-level behavior:

- image-branch gradient norm,
- tabular-branch gradient norm,
- tabular-to-image gradient ratio,
- image-branch BatchNorm drift,
- training loss,
- validation behavior,
- wall time.

The first observation was important: optimizer assignment clearly changed the internal learning trajectory, but the from-scratch image branch remained weak. This suggested that the image modality was not inherently useless; rather, the branch was representation-immature under severe class imbalance and limited training budget.

## 2. NB1 - from-scratch control

NB1 formalized the original observation under a cleaner shared skeleton. It used the controlled neural subset, retained all malignant examples, used patient-grouped splitting, added image-only and tabular-only baselines, and selected checkpoints using the high-sensitivity partial-area metric.

The result showed that from-scratch image-only learning was weak, while tabular-only learning was already strong. Fusion improved over image-only, but the visual branch still did not carry the model. This confirmed the initial concern: a randomly initialized CNN was not enough for strong visual representation learning in this rare-positive setting.

## 3. NB2 - pretrained partial fine-tuning

NB2 tested whether the weakness of the image branch was caused by the modality itself or by representation immaturity. The custom CNN was replaced by a pretrained ResNet18 branch with partial fine-tuning. The same optimizer families were compared under the same general protocol.

This changed the story substantially. Image-only performance improved strongly, and pretrained late fusion became the strongest neural setting. The best neural model was the pretrained late-fusion model with uniform AdamW, reaching held-out test pAUC 0.1512, AP 0.2551, and broad ranking score 0.9347. This demonstrated that pretrained image representations can add complementary signal to metadata.

## 4. NB3 - full-metadata GBDT ensemble

The neural notebooks were bounded by image decoding and training time. NB3 expanded the study to the complete 401,059-row metadata table. It trained LightGBM, XGBoost, and CatBoost and combined them by rank averaging.

This experiment confirmed that engineered 3D-TBP metadata is a highly predictive modality at full dataset scale. The metadata-only GBDT ensemble reached held-out test pAUC around 0.1450. This result supports the paper's interpretation that tabular descriptors are strong and helps explain why metadata often dominates in the neural fusion experiments.

## 5. NB4 - intermediate fusion ablation

NB4 tested whether fusing earlier would improve over standard late fusion. Instead of combining two separate embeddings at the end, the model injected the image embedding into the tabular pathway earlier.

The result did not beat pretrained late fusion. This negative result is useful: fusion location matters, and earlier integration does not automatically produce better modality use.

## 6. Kaggle notebook

A Kaggle-ready metadata GBDT notebook was created to generate a competition-compatible submission. It produced a much stronger external result than the earliest prototype submission. The previous prototype was around 0.02000, while the Kaggle-trained metadata GBDT notebook produced approximately 0.09500 private and 0.11234 public score. This is not leaderboard-level, but it confirms that the full-metadata pipeline learned meaningful external signal.

## Final development interpretation

The project began as an optimizer-dynamics study and evolved into a representation-maturity-dependent multimodal learning study. The central conclusion became stronger:

- From-scratch visual learning is weak under rare-positive imbalance.
- Pretraining activates the image branch.
- Late fusion becomes useful when the image branch has mature representation.
- Metadata remains a very strong modality.
- Decoupled learning rates alone are insufficient.
- Optimizer assignment matters, but its effect depends on representation maturity and modality strength.
