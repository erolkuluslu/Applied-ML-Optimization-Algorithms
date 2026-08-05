# Journal Revision TODO

The current report is complete for the project and ready as an IEEE-style course/research manuscript. For an actual SCI/SCIE journal submission, the following items should be added.

## Required for stronger journal submission

1. Multi-seed experiments
   - Repeat NB1, NB2, and NB4 with at least 5 random seeds.
   - Report mean, standard deviation, confidence intervals, and paired tests.

2. True image/metadata stacking
   - Generate out-of-fold predictions from NB2.
   - Add them to NB3 as an additional feature.
   - Compare metadata-only GBDT, neural fusion, and stacked/blended versions.

3. Kaggle and external validation
   - Submit NB2, NB3, and NB2+NB3 blends separately.
   - Report public/private competition scores carefully.
   - Avoid presenting Kaggle score as clinical validation.

4. Calibration and clinical operating points
   - Select thresholds by validation sensitivity constraints.
   - Report specificity, recall, precision, AP, pAUC, and calibration error.

5. Gradient-balancing baselines
   - Compare against OGM-GE, AGM, CGGM, MMPareto, or auxiliary unimodal losses.

## Target journal suggestion

A realistic target after multi-seed expansion would be Neurocomputing, Computer Methods and Programs in Biomedicine, Applied Intelligence, or IEEE Access. Very high-tier venues such as TPAMI, TMI, or Medical Image Analysis would require substantially broader validation and stronger novelty claims.
