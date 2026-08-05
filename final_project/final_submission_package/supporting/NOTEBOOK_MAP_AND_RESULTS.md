# Notebook Map and Results

## Overall project idea

The project studies how optimizer assignment affects a multimodal model for ISIC 2024 skin-lesion classification. The model uses two modalities:

1. lesion image crops,
2. engineered 3D-TBP metadata.

The core question is whether optimizer choice should be treated as a branch-wise design variable, and whether the answer changes when the image branch is from-scratch versus pretrained.

## Notebook roles

| Notebook | Role | Main purpose |
|---|---|---|
| Original optimizer notebook | Initial diagnostic prototype | Established branch-gradient and BatchNorm drift tracking. |
| NB1 | From-scratch CNN late-fusion control | Tests optimizer behavior when visual representation is immature. |
| NB2 | Pretrained ResNet18 partial fine-tuning | Tests whether visual maturity changes optimizer ranking and fusion utility. |
| NB3 | Full-metadata GBDT ensemble | Tests metadata strength at complete dataset scale and creates a Kaggle submission artifact. |
| NB4 | Intermediate fusion ablation | Tests whether earlier feature-level fusion improves over late fusion. |

## Main neural results

| Regime | Experiment | Best val pAUC | Best epoch | Test broad ranking | Test AP | Test pAUC |
|---|---|---:|---:|---:|---:|---:|
| NB1 from-scratch | Image-only baseline | 0.0683 | 1 | 0.8054 | 0.0399 | 0.0947 |
| NB1 from-scratch | Tabular-only baseline | 0.1293 | 5 | 0.9087 | 0.1482 | 0.1373 |
| NB1 from-scratch | Uniform Adam fusion | 0.1338 | 12 | 0.9130 | 0.1600 | 0.1390 |
| NB1 from-scratch | Decoupled LR fusion | 0.1291 | 3 | 0.8991 | 0.1460 | 0.1317 |
| NB1 from-scratch | Asymmetric fusion | 0.1380 | 14 | 0.9162 | 0.1694 | 0.1336 |
| NB1 from-scratch | AdaGrad-vision fusion | 0.1280 | 3 | 0.9155 | 0.1500 | 0.1371 |
| NB2 pretrained | Image-only baseline | 0.1332 | 22 | 0.8864 | 0.1665 | 0.1220 |
| NB2 pretrained | Tabular-only baseline | 0.1293 | 5 | 0.9087 | 0.1482 | 0.1373 |
| NB2 pretrained | Uniform AdamW fusion | 0.1470 | 24 | 0.9347 | 0.2551 | 0.1512 |
| NB2 pretrained | Decoupled LR fusion | 0.1373 | 9 | 0.9238 | 0.2429 | 0.1363 |
| NB2 pretrained | Asymmetric fusion | 0.1393 | 10 | 0.9104 | 0.1987 | 0.1306 |
| NB2 pretrained | AdaGrad-vision fusion | 0.1442 | 19 | 0.9159 | 0.2064 | 0.1353 |
| NB4 intermediate | Uniform AdamW | 0.1457 | 12 | 0.9125 | 0.2104 | 0.1337 |
| NB4 intermediate | Decoupled LR | 0.1363 | 6 | 0.9060 | 0.2048 | 0.1319 |
| NB4 intermediate | Asymmetric | 0.1436 | 22 | 0.9033 | 0.1978 | 0.1255 |
| NB4 intermediate | AdaGrad-vision | 0.1469 | 16 | 0.9099 | 0.1905 | 0.1321 |

## Full-metadata GBDT results

| Model | Val broad ranking | Val pAUC | Val AP | Test broad ranking | Test pAUC | Test AP |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.9541 | 0.1680 | 0.0358 | 0.9225 | 0.1450 | 0.0544 |
| XGBoost | 0.9470 | 0.1587 | 0.0844 | 0.9119 | 0.1297 | 0.0495 |
| CatBoost | 0.9695 | 0.1789 | 0.0612 | 0.9259 | 0.1449 | 0.1093 |
| Ensemble | 0.9701 | 0.1789 | 0.0939 | 0.9267 | 0.1450 | 0.0722 |

## Key conclusion

The best neural setting is NB2 pretrained late fusion with uniform AdamW. The strongest metadata-only setting is NB3 full-metadata GBDT ensemble. The main scientific conclusion is not that one optimizer universally wins, but that optimizer effectiveness depends on the maturity of the representation and the strength of the modality.
