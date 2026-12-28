# Label disagreement and calibration on MHIST

Does training on pathologist disagreement give better-calibrated and better-ranked predictions than training on majority-vote labels, and how does that compare with plain temperature scaling?

**Short answer.** Training on soft labels (the fraction of the 7 pathologists who chose SSA) gave a small but consistent gain in AUC (0.930 vs 0.915) and, even after temperature scaling is applied to both models, lower NLL and Brier score. It did not improve calibration as measured by ECE: after temperature scaling, all three strategies were at about 0.03, which is roughly the noise floor for a test set of this size. Weighting the loss by annotator agreement did not help beyond temperature scaling.

## Data

[MHIST](https://bmirds.github.io/MHIST/) (Wei et al., 2021): 3,152 colorectal polyp images (224x224). Task: hyperplastic polyp (HP, benign) vs sessile serrated adenoma (SSA, precancerous). Each image was labeled by 7 pathologists; the official label is the majority vote, and the annotation file records how many of the 7 chose SSA.

| split | images | SSA | HP |
|---|---|---|---|
| train (official) | 2,175 | 630 (29%) | 1,545 |
| test (official) | 977 | 360 (37%) | 617 |

A validation set of 327 images (15%, stratified) was carved out of the official train split, leaving 1,848 for training. The test set was never used for any decision. Always predicting HP would score 63.2% accuracy on the test set, so AUC and calibration are more informative than accuracy here.

## Method

- **Model:** ImageNet-pretrained ResNet-50 (torchvision), final layer replaced with a single logit (SSA = positive class), all weights fine-tuned.
- **Training:** AdamW (lr 1e-4, weight decay 1e-4), batch size 64, 20 epochs, cosine learning-rate schedule, flip / 90-degree rotation / light color-jitter augmentation, mixed precision on GPU.
- **Checkpoint selection:** the epoch with the best validation AUC (ties broken by validation NLL), on hard labels, using the same rule for every strategy.
- **Seeds:** 3 training seeds per strategy (the train/validation split is fixed).

Three label strategies, all trained with binary cross-entropy:

| strategy | target | loss weight |
|---|---|---|
| `hard` | majority vote (0/1) | 1 |
| `soft` | fraction of 7 pathologists who chose SSA (e.g. 5/7 = 0.71) | 1 |
| `weighted` | majority vote (0/1) | annotator agreement, max(p, 1-p), normalised to mean 1 |

**Post-hoc baseline:** temperature scaling, a single scalar fitted per run by minimising validation NLL, applied to the test logits.

**Evaluation (test set, 977 images):** AUC, expected calibration error (ECE, 15 equal-width bins), NLL, Brier score and accuracy, each raw and temperature-scaled. Results are averaged over seeds. 95% confidence intervals come from bootstrapping the test images 1,000 times; the same resamples are used for every strategy, so differences between strategies are paired.

## Results

Mean over 3 seeds. Full table with confidence intervals and seed standard deviations: [`mhist_results-20261223/summary.md`](mhist_results-20261223/summary.md).

| strategy | calibration | AUC | ECE | NLL | Brier | accuracy |
|---|---|---|---|---|---|---|
| hard | raw | 0.915 | 0.048 | 0.386 | 0.112 | 0.847 |
| hard | temp-scaled | 0.915 | 0.029 | 0.360 | 0.110 | 0.847 |
| soft | raw | **0.930** | 0.096 | 0.359 | 0.109 | 0.863 |
| soft | temp-scaled | **0.930** | 0.029 | **0.323** | **0.099** | 0.863 |
| weighted | raw | 0.920 | 0.065 | 0.403 | 0.111 | 0.855 |
| weighted | temp-scaled | 0.920 | 0.024 | 0.351 | 0.106 | 0.855 |

![Reliability diagrams](mhist_results-20261223/reliability.png)

*Reliability diagrams, pooled over seeds. Top: raw. Bottom: temperature-scaled. Bars on the dashed diagonal mean confidence matches accuracy. The ECE in each title is pooled over seeds, so it differs slightly from the per-seed averages in the table.*

### Findings

1. **Soft labels improved ranking.** AUC rose from 0.915 to 0.930 (difference +0.015, 95% CI +0.006 to +0.023). Weighted labels showed no clear gain (+0.005, CI -0.001 to +0.011). With only 3 seeds, and hard-label AUC varying by about ±0.010 between seeds, I treat this as suggestive rather than settled.
2. **Soft labels were more stable.** Seed-to-seed standard deviation of AUC was 0.002 for soft vs 0.010 for hard and 0.009 for weighted. In the training logs, hard and weighted runs usually peaked in validation AUC early (epochs 4 to 11) and then declined as they overfit, while soft runs stayed near their peak. That is consistent with soft labels acting as a regularizer; I did not test that directly.
3. **Raw calibration differed by design.** Hard and weighted models were over-confident (fitted temperatures 1.3 to 2.2), while soft models were under-confident (0.53 to 0.60), because soft targets keep ambiguous images near 50%. ECE is measured against hard labels, so soft labels looked worse raw (0.096 vs 0.048).
4. **Temperature scaling erased the ECE differences.** After scaling, all strategies had ECE of 0.024 to 0.029. Simulating a perfectly calibrated model at this test-set size gives an ECE of about 0.027, so these values are at the noise floor.
5. **Soft labels still won on proper scoring rules, even with temperature scaling on both sides.** Soft/temp vs hard/temp: NLL -0.036 (CI -0.053 to -0.018), Brier -0.012 (CI -0.017 to -0.006), ECE -0.000 (CI -0.015 to +0.011). Soft labels also matched the NLL of temperature-scaled hard labels *without* any post-hoc step (soft/raw vs hard/temp: NLL -0.001, CI -0.020 to +0.016).
6. **Weighted labels did not beat the simple baseline.** Weighted/temp vs hard/temp was not distinguishable on AUC, ECE or NLL (NLL -0.008, CI -0.020 to +0.004).

### Error vs pathologist disagreement

"Dissenters" is the number of the 7 pathologists who disagreed with the majority (0 = unanimous, 3 = a 4-vs-3 split). Raw predictions, averaged over seeds.

| strategy | Spearman(disagreement, model entropy) | error, 0 dissenters (n=323) | 1 (n=304) | 2 (n=186) | 3 (n=164) |
|---|---|---|---|---|---|
| hard | 0.374 | 0.056 | 0.111 | 0.238 | 0.327 |
| soft | 0.497 | 0.047 | 0.096 | 0.204 | 0.315 |
| weighted | 0.394 | 0.051 | 0.101 | 0.211 | 0.337 |

Error rises steeply with pathologist disagreement for every strategy, from about 5% on unanimous images to about 32% on 4-vs-3 splits. The soft-label model's uncertainty tracks disagreement more closely (Spearman 0.50 vs 0.37 for hard). Soft had slightly lower error at 0 to 2 dissenters and was about equal at 3. These per-bin error rates have no confidence intervals, so they are descriptive only.

## Limitations

- One dataset, one architecture, 3 seeds per strategy. A different backbone or dataset could change the ranking of strategies.
- The bootstrap intervals resample test images only; they do not include training-seed variance (see the seed SDs) or train/validation split variance.
- Binned ECE is biased upward on bootstrap resamples (a point estimate can sit at the edge of its own interval). I rely on NLL, Brier and the paired differences for conclusions about calibration.
- ECE is computed against majority-vote labels. Soft-label training targets a different notion of calibration (agreement with the annotator vote fraction), which I did not evaluate.
- MHIST has no patient IDs, so the train/validation split is by image, and images from the same patient could appear on both sides. How the official train/test split was made is documented in the MHIST paper.
- The validation set both selected the checkpoint and fitted the temperature.
- No external validation and no distribution-shift test. Hyperparameters were not tuned per strategy.
- Nothing here has been tested for clinical use.

## Reproduce

Run on Google Colab (Python 3.13.18, T4 GPU, CUDA 13.0 build of PyTorch). Package versions are pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
python prepare_data.py --zip images.zip --annotations annotation.csv --md5 MD5SUMs.txt
python train.py --strategy hard --epochs 2 --limit 200 --out-dir sanity_results   # quick check
bash run_all.sh        # 3 strategies x 3 seeds (about 16 s per epoch on a T4), then evaluation
```

The MHIST images and annotations are not included; request them from the dataset authors at the link above.

## Files

| file | purpose |
|---|---|
| `prepare_data.py` | checks the download's MD5, unpacks images, validates annotations |
| `data.py`, `model.py` | data loading and splits; ResNet model |
| `train.py` | trains one model (one strategy, one seed) and saves its predictions |
| `evaluate.py` | metrics, bootstrap intervals, temperature scaling, plots, disagreement analysis |
| `run_all.sh` | runs the 9 training runs and the evaluation |
| `mhist_results-20261223/` | results from the run reported above |

## References

- Wei, J. et al. *A Petri Dish for Histopathology Image Analysis.* AIME 2021. (MHIST)
- Guo, C. et al. *On Calibration of Modern Neural Networks.* ICML 2017. (temperature scaling)
- He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR 2016. (ResNet)
