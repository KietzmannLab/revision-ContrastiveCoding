# Report: “Contrastive learning explains the emergence and function of visual category-selective regions”

Prince, J. S., Alvarez, G. A., & Konkle, T. (2024). *Science Advances*.
DOI: [10.1126/sciadv.adl1776](https://doi.org/10.1126/sciadv.adl1776)

Analysis code: <https://github.com/KietzmannLab/revision-ContrastiveCoding> (folder `revision/`).

Accompanying files: this report comes with the folder `revision-contrastive-coding-package/`, which contains every figure and table cited here at the same `outputs/...` paths, and the LAION-fMRI images and single trials used for the replication and for every generalization split (`image_indices/`). Its `README.md` describes the files.

**Contents**

- [1. Authors of the replication](#1-authors-of-the-replication)
- [2. Main findings of the original study](#2-main-findings-of-the-original-study)
- [3. Replication](#3-replication)
  - [Methods](#methods)
    - [Scope](#scope)
    - [Pipeline](#pipeline)
    - [Models](#models)
    - [Outcome measures](#outcome-measures)
    - [How the methods were translated to LAION-fMRI](#how-the-methods-were-translated-to-laion-fmri)
    - [Meaningful changes from the original study](#meaningful-changes-from-the-original-study)
  - [Results](#results)
    - [Summary](#summary)
    - [Finding R1: univariate profile prediction (Fig. 4 A)](#finding-r1-univariate-profile-prediction-fig-4-a)
    - [Finding R2: multivariate RDM prediction (Fig. 4 B)](#finding-r2-multivariate-rdm-prediction-fig-4-b)
    - [Finding R3: contrastive model vs. face-trained (VGGFace) model in face ROIs](#finding-r3-contrastive-model-vs-face-trained-vggface-model-in-face-rois)
    - [Plots](#plots)
    - [Interpretation](#interpretation)
- [4. Results of the generalization](#4-results-of-the-generalization)
  - [Methods](#methods-1)
  - [Results](#results-1)
  - [Comparison with the replication](#comparison-with-the-replication)
  - [Interpretation](#interpretation-1)
- [5. Conclusion](#5-conclusion)
- [6. Limitations](#6-limitations)
- [7. Supplementary material](#7-supplementary-material)
  - [S1. Computational reproduction of the model-side findings (Figs. 1, 2, 5)](#s1-computational-reproduction-of-the-model-side-findings-figs-1-2-5)
  - [S2. Rebuilt ImageNet validation set for the lesioning analysis (Fig. 2)](#s2-rebuilt-imagenet-validation-set-for-the-lesioning-analysis-fig-2)
  - [S3. Group-level results for all ROIs](#s3-group-level-results-for-all-rois)
  - [S4. Subject-level permutation tests for all ROIs (replication)](#s4-subject-level-permutation-tests-for-all-rois-replication)
  - [S5. Noise ceilings (LAION-fMRI test set shared-12rep, GSN)](#s5-noise-ceilings-laion-fmri-test-set-shared-12rep-gsn)
  - [S6. Generalization: subject-level permutation counts and plots for all ROIs](#s6-generalization-subject-level-permutation-counts-and-plots-for-all-rois)
  - [S7. Note on the original statistics](#s7-note-on-the-original-statistics)
  - [S8. Where to find everything](#s8-where-to-find-everything)
- [8. AI usage](#8-ai-usage)

---

## 1. Authors of the replication

- **Laura Kühl**
  - Affiliation: Institute of Cognitive Science, University of Osnabrück
  - Conflict of interest: None
- **Oleksii Shtyria**
  - Affiliation: Institute of Cognitive Science, University of Osnabrück
  - Conflict of interest: None
- **Alexander Kroner (supervisor)**
  - Affiliation: Institute of Cognitive Science, University of Osnabrück
  - Conflict of interest: None


---

## 2. Main findings of the original study

- Fig. 1: Category-selective units emerge in a self-supervised model, especially in later layers.
- Fig. 2: Lesions to category-selective units in the model result in substantial recognition deficits.
- Fig. 4: Encoding models and RSA reveal a better alignment between the self-supervised AlexNet and category-selective brain regions than other models (untrained, face-trained, GistPC, Gabor).
- Fig. 5: Category-selective axes become more pronounced throughout the model layers in a two-dimensional PC space.

---

## 3. Replication

### Methods

#### Scope
Only the Fig. 4 finding involves fMRI data.
- **This section:** we replicated it on LAION-fMRI as three results: univariate profile prediction (R1), RDM prediction (R2) and the comparison with the face-trained model in face ROIs (R3).
- **Section 4:** we tested how well these results generalize to new test images.
- **Supplementary S1:** the Fig. 1, 2 and 5 findings depend only on the model and ImageNet, so they cannot be tested with LAION-fMRI. We reran them with the authors' code as a computational reproduction.

#### Pipeline

- **Code.** We converted the authors' analysis notebooks (`PROJECT_DNFFA/NOTEBOOKS`) into scripts (`revision/scripts/00`–`07`) without changing the analysis logic. They use the authors' helper library (`jsputils`) for the localizer, the encoding models and the scoring.
- **Validation on the original data.** We ran our Fig. 4 code on the authors' original NSD encoding outputs (Dataverse, `3-Encoding.zip`). It reproduces the paper's means (e.g. FFA-1 univariate r = 0.58, VGGFace 0.32) and the published significance counts.
- **Model side.** We recomputed the selective units with our code. They match the authors' published unit masks (Supplementary S1).
- **New scripts:** `08_encoding_permutation.py` (single-subject statistics), `09_generalization.py` (generalization), and `compare_*.py` (comparisons with the original results).

#### Models

All model settings are the same as in the original:

| Model | Weights | Units used | Mapping to voxels |
|---|---|---|---|
| Contrastive (Barlow Twins AlexNet) | public | units selective for the ROI's preferred domain (vpnl-floc localizer, FDR p < .05) | lasso, non-negative weights, α = 0.1 |
| Untrained (same architecture) | random initialization | same selection | lasso, non-negative weights, α = 0.001 |
| Face-trained (VGGFace AlexNet) | authors' Dataverse checkpoint | whole layers; face ROIs only | lasso, non-negative weights, α = 0.1 |
| GistPC, Gabor | Python port of the authors' MATLAB feature code | all features | OLS |

For each subject, ROI and model, the layer with the best validation score is selected, and its test score is reported (as in the original).

#### Outcome measures

Both are the same as in the original:

- **Univariate profile prediction:** Pearson r between the predicted and the measured ROI-mean response across the test images.
- **Multivariate RDM prediction:** Pearson r between the predicted and the measured RDM. RDMs use correlation distance across voxels.

#### How the methods were translated to LAION-fMRI

We wrote a loader (`revision/dnffa/laion.py`) that gives LAION-fMRI the same interface as the authors' NSD loader. The encoding and noise-ceiling code therefore runs on it unchanged.

| | Original (NSD) | Replication (LAION-fMRI) |
|---|---|---|
| Subjects | 8 (`subj01`–`subj08`) | 5 (`sub-01`, `sub-03`, `sub-05`, `sub-06`, `sub-07`) |
| ROIs | 11: FFA-1, FFA-2, OFA, PPA, OPA, EBA, FBA-1, FBA-2, VWFA-1, VWFA-2, OWFA | 9: the same, except a single FBA and no OWFA |
| Training images | `nonshared1000-3rep-batch0`: 1000 subject-specific images × 3 reps | `unique1000-4rep-batch0`: 1000 subject-specific images × 4 reps (same selection rule) |
| Validation images | `nonshared1000-3rep-batch1` | `unique1000-4rep-batch1` |
| Test images | `special515`: 515 shared images × 3 reps | `shared-12rep`: 866 shared images × 12 reps |
| Voxel selection | ncsnr > 0.3 | ncsnr > 0.3, with ncsnr recovered from LAION-fMRI's `Noiseceiling4rep` map |
| Betas | z-scored per voxel within session | same |
| Stimuli | COCO images, 425 × 425 | LAION images, resized from 1000 × 1000 to 425 × 425 (the NSD size) |

**Noise ceilings.** We computed noise ceilings on the test set with GSN (`rsa_noise_ceiling`), using the public version. The authors used an unreleased GSN version. The public Python port has bugs in its split-half simulation, which we patched (`revision/patches/`).

**Statistics at the group level (as in the original).** We ran paired t-tests across subjects comparing the contrastive model with each alternative, per ROI and metric, and report Cohen's d_z. Bonferroni correction:

- **Replication:** 30 tests (3 face ROIs × 4 alternatives + 6 other ROIs × 3 alternatives).
- **Original:** the analysis notebook uses 36 tests. The published counts only come out with 58 tests, because the revision notebook also counted IPCL and supervised models.
- **Consequence for power:** with 5 subjects (df = 4) and 30 tests, a comparison needs t > 7.53 to be significant. In the original (df = 7, 58 tests) the threshold is t > 5.55.

**Statistics at the subject level (new).** With only 5 subjects, we also tested each subject on their own with a permutation test:

- **Null distribution:** for each test image, the two models' predictions are swapped with probability 0.5, and both model–brain correlations are recomputed. For the RDM metric, both predicted RDMs are rebuilt.
- **Permutations and p-value:** 10,000 permutations; one-sided p = (1 + #{null ≥ observed}) / (1 + 10,000). The smallest possible p is therefore 1.0 × 10⁻⁴.
- **Correction:** Bonferroni over the same 30 tests, within each subject and metric (α = 0.0017).

#### Meaningful changes from the original study

- Different dataset: LAION-fMRI instead of NSD, with 5 instead of 8 subjects, a different image set, more repetitions per image (4 for training, 12 for test, vs. 3 and 3), and a larger test set (866 vs. 515 images).
- ROI set: a single FBA instead of FBA-1/FBA-2, and no OWFA. This gives 30 instead of 36 tests.
- Subject-level permutation tests added because of the small number of subjects.
- The untrained network is initialized with a fixed seed so that the permutation tests can refit the same network. The original drew an unseeded network.
- Public GSN with bug fixes instead of the authors' unreleased version.

### Results

#### Summary

| | Original (NSD, 8 subj.) | Replication (LAION, 5 subj.) |
|---|---|---|
| Contrastive > untrained / GistPC / Gabor, univariate (group t-tests) | 31/33 significant (58-test Bonferroni) | 25/27 significant (30-test Bonferroni) |
| Contrastive > untrained / GistPC / Gabor, RDM (group t-tests) | 29/33 | 24/27 |
| Contrastive > face-trained model in face ROIs (group t-tests) | 6/6 | 5/6 |
| Subject-level permutation tests (all comparisons, both metrics) | not run | 300/300 significant |

**Per-subject p-values.** We ran 300 subject-level tests: 5 subjects × 9 ROIs × 3–4 alternatives × 2 metrics. Every one gave p = 1.0 × 10⁻⁴, the smallest possible value with 10,000 permutations (Bonferroni-adjusted p = 0.003). In every subject, ROI and comparison, the observed difference r(contrastive) − r(alternative) was larger than all 10,000 permuted differences. Per-subject effect sizes (r(contrastive) − r(alternative)) are in the tables below and in Supplementary S4.

#### Finding R1: univariate profile prediction (Fig. 4 A)

The table below shows the four ROIs in the paper's figure; all nine ROIs are in Supplementary S3. "orig / repl" gives the mean across subjects for the original and the replication. \* = significant after Bonferroni correction.

| ROI | Contrastive vs. | r contrastive (orig / repl) | r alternative (orig / repl) | original: t (df), p_bonf(58) | replication: t (df), p_bonf(30), d_z | subjects sig. (perm.) |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | 0.58 / 0.67 | 0.22 / 0.20 | 20.9 (7), 8.3e-06 * | 24.0 (4), 5.4e-04 *, 10.7 | 5/5 |
| FFA-1 | GistPC | 0.58 / 0.67 | 0.01 / 0.03 | 15.6 (7), 6.2e-05 * | 22.9 (4), 6.4e-04 *, 10.3 | 5/5 |
| FFA-1 | Gabor | 0.58 / 0.67 | 0.19 / 0.14 | 17.2 (7), 3.2e-05 * | 16.3 (4), 0.002 *, 7.3 | 5/5 |
| FFA-1 | Face-trained model | 0.58 / 0.67 | 0.32 / 0.41 | 14.7 (7), 9.5e-05 * | 9.0 (4), 0.025 *, 4.0 | 5/5 |
| PPA | Untrained | 0.69 / 0.67 | 0.03 / 0.05 | 25.7 (7), 2.0e-06 * | 23.2 (4), 6.2e-04 *, 10.4 | 5/5 |
| PPA | GistPC | 0.69 / 0.67 | 0.02 / 0.10 | 16.8 (7), 3.7e-05 * | 9.7 (4), 0.019 *, 4.3 | 5/5 |
| PPA | Gabor | 0.69 / 0.67 | 0.28 / 0.22 | 18.5 (7), 1.9e-05 * | 59.3 (4), 1.5e-05 *, 26.5 | 5/5 |
| EBA | Untrained | 0.48 / 0.62 | 0.18 / 0.14 | 19.4 (7), 1.4e-05 * | 42.5 (4), 5.5e-05 *, 19.0 | 5/5 |
| EBA | GistPC | 0.48 / 0.62 | -0.00 / -0.02 | 19.5 (7), 1.4e-05 * | 28.1 (4), 2.9e-04 *, 12.5 | 5/5 |
| EBA | Gabor | 0.48 / 0.62 | 0.13 / 0.16 | 26.4 (7), 1.7e-06 * | 20.9 (4), 9.3e-04 *, 9.3 | 5/5 |
| VWFA-1 | Untrained | 0.28 / 0.47 | 0.08 / 0.18 | 5.1 (7), 0.078 | 8.5 (4), 0.031 *, 3.8 | 5/5 |
| VWFA-1 | GistPC | 0.28 / 0.47 | 0.02 / 0.07 | 5.9 (7), 0.037 * | 7.4 (4), 0.052, 3.3 | 5/5 |
| VWFA-1 | Gabor | 0.28 / 0.47 | 0.07 / 0.10 | 9.1 (7), 0.002 * | 8.0 (4), 0.040 *, 3.6 | 5/5 |

- **Result:** the contrastive model's selective units predicted every ROI's univariate profile much better than the untrained, GistPC and Gabor models: 25 of 27 group tests significant, d_z = 2.9–29.9.
- **Non-significant group tests:** OPA vs. GistPC (t(4) = 6.5, p_bonf = 0.087) and VWFA-1 vs. GistPC (t(4) = 7.4, p_bonf = 0.052). Both effects are large (d_z = 2.9 and 3.3) and significant in all 5 subjects individually. They miss the group threshold (t > 7.53) because GistPC varies a lot between subjects.
- **The original** also had 2 non-significant comparisons, also in word-selective ROIs (VWFA-1 and VWFA-2 vs. untrained).
- **Prediction levels** are higher than in the original in most ROIs: FFA-1 0.67 vs. 0.58, EBA 0.62 vs. 0.48, VWFA-1 0.47 vs. 0.28. They are about equal in PPA (0.67 vs. 0.69) and OPA (0.55 vs. 0.54). The baselines are at similar levels to the original.
- **Per subject (permutation tests):**

| ROI | Contrastive vs. | sub-01 | sub-03 | sub-05 | sub-06 | sub-07 |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | +0.44 (0.64 vs 0.20) | +0.48 (0.67 vs 0.19) | +0.48 (0.67 vs 0.19) | +0.44 (0.64 vs 0.20) | +0.55 (0.74 vs 0.20) |
| FFA-1 | GistPC | +0.68 (0.64 vs -0.04) | +0.54 (0.67 vs 0.13) | +0.64 (0.67 vs 0.03) | +0.66 (0.64 vs -0.02) | +0.70 (0.74 vs 0.04) |
| FFA-1 | Gabor | +0.47 (0.64 vs 0.17) | +0.50 (0.67 vs 0.17) | +0.48 (0.67 vs 0.19) | +0.56 (0.64 vs 0.07) | +0.64 (0.74 vs 0.10) |
| FFA-1 | Face-trained model | +0.25 (0.64 vs 0.39) | +0.24 (0.67 vs 0.43) | +0.19 (0.67 vs 0.48) | +0.28 (0.64 vs 0.35) | +0.37 (0.74 vs 0.37) |
| PPA | Untrained | +0.61 (0.70 vs 0.09) | +0.60 (0.67 vs 0.08) | +0.73 (0.67 vs -0.06) | +0.58 (0.66 vs 0.08) | +0.61 (0.67 vs 0.06) |
| PPA | GistPC | +0.67 (0.70 vs 0.03) | +0.42 (0.67 vs 0.26) | +0.45 (0.67 vs 0.22) | +0.69 (0.66 vs -0.03) | +0.67 (0.67 vs -0.00) |
| PPA | Gabor | +0.45 (0.70 vs 0.25) | +0.45 (0.67 vs 0.23) | +0.47 (0.67 vs 0.20) | +0.43 (0.66 vs 0.23) | +0.45 (0.67 vs 0.22) |
| EBA | Untrained | +0.45 (0.59 vs 0.13) | +0.51 (0.65 vs 0.15) | +0.51 (0.67 vs 0.16) | +0.47 (0.61 vs 0.14) | +0.49 (0.60 vs 0.12) |
| EBA | GistPC | +0.65 (0.59 vs -0.06) | +0.62 (0.65 vs 0.03) | +0.71 (0.67 vs -0.04) | +0.67 (0.61 vs -0.06) | +0.57 (0.60 vs 0.03) |
| EBA | Gabor | +0.39 (0.59 vs 0.20) | +0.46 (0.65 vs 0.20) | +0.52 (0.67 vs 0.16) | +0.49 (0.61 vs 0.11) | +0.48 (0.60 vs 0.12) |
| VWFA-1 | Untrained | +0.37 (0.54 vs 0.16) | +0.29 (0.43 vs 0.14) | +0.17 (0.41 vs 0.24) | +0.30 (0.48 vs 0.19) | +0.34 (0.50 vs 0.16) |
| VWFA-1 | GistPC | +0.55 (0.54 vs -0.01) | +0.28 (0.43 vs 0.14) | +0.30 (0.41 vs 0.11) | +0.37 (0.48 vs 0.12) | +0.51 (0.50 vs -0.01) |
| VWFA-1 | Gabor | +0.39 (0.54 vs 0.15) | +0.35 (0.43 vs 0.08) | +0.22 (0.41 vs 0.19) | +0.40 (0.48 vs 0.09) | +0.51 (0.50 vs -0.01) |

Cells: r(contrastive) − r(alternative), with r(contrastive) vs. r(alternative) in brackets. p = 1.0 × 10⁻⁴ in every cell (all significant).

#### Finding R2: multivariate RDM prediction (Fig. 4 B)

| ROI | Contrastive vs. | r contrastive (orig / repl) | r alternative (orig / repl) | original: t (df), p_bonf(58) | replication: t (df), p_bonf(30), d_z | subjects sig. (perm.) |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | 0.47 / 0.44 | 0.07 / 0.03 | 22.4 (7), 5.1e-06 * | 19.0 (4), 0.001 *, 8.5 | 5/5 |
| FFA-1 | GistPC | 0.47 / 0.44 | 0.02 / 0.03 | 21.6 (7), 6.7e-06 * | 20.7 (4), 9.7e-04 *, 9.3 | 5/5 |
| FFA-1 | Gabor | 0.47 / 0.44 | 0.04 / 0.02 | 23.9 (7), 3.4e-06 * | 23.9 (4), 5.5e-04 *, 10.7 | 5/5 |
| FFA-1 | Face-trained model | 0.47 / 0.44 | 0.16 / 0.11 | 29.3 (7), 8.1e-07 * | 18.0 (4), 0.002 *, 8.0 | 5/5 |
| PPA | Untrained | 0.46 / 0.38 | 0.01 / 0.00 | 45.0 (7), 4.1e-08 * | 13.6 (4), 0.005 *, 6.1 | 5/5 |
| PPA | GistPC | 0.46 / 0.38 | 0.04 / 0.05 | 38.0 (7), 1.3e-07 * | 9.5 (4), 0.020 *, 4.3 | 5/5 |
| PPA | Gabor | 0.46 / 0.38 | 0.08 / 0.03 | 34.9 (7), 2.4e-07 * | 12.1 (4), 0.008 *, 5.4 | 5/5 |
| EBA | Untrained | 0.45 / 0.44 | 0.07 / 0.03 | 23.2 (7), 4.0e-06 * | 26.0 (4), 3.9e-04 *, 11.6 | 5/5 |
| EBA | GistPC | 0.45 / 0.44 | 0.03 / 0.03 | 21.1 (7), 7.9e-06 * | 24.4 (4), 5.0e-04 *, 10.9 | 5/5 |
| EBA | Gabor | 0.45 / 0.44 | 0.05 / 0.02 | 21.8 (7), 6.2e-06 * | 28.6 (4), 2.7e-04 *, 12.8 | 5/5 |
| VWFA-1 | Untrained | 0.41 / 0.35 | 0.07 / 0.04 | 11.9 (7), 3.9e-04 * | 10.4 (4), 0.015 *, 4.6 | 5/5 |
| VWFA-1 | GistPC | 0.41 / 0.35 | 0.02 / 0.04 | 11.8 (7), 4.1e-04 * | 12.0 (4), 0.008 *, 5.4 | 5/5 |
| VWFA-1 | Gabor | 0.41 / 0.35 | 0.04 / 0.03 | 12.8 (7), 2.3e-04 * | 12.6 (4), 0.007 *, 5.6 | 5/5 |

- **Result:** the contrastive model predicted the RDM of every ROI far better than the untrained, GistPC and Gabor models. 24 of 27 group tests were significant, with d_z = 2.4–12.8.
- **Non-significant group tests:** the three VWFA-2 comparisons (t(4) = 5.3–5.4, p_bonf = 0.17–0.19, d_z ≈ 2.4). With the published correction, the same three VWFA-2 comparisons were also non-significant in the original (p_bonf = 0.06–0.07). Two things drive this:
  - VWFA-2 has the lowest and most variable RDM noise ceiling (0.39–0.79 across subjects; Supplementary S5).
  - Its contrastive score varies a lot between subjects (0.26 ± 0.11; sub-03's advantage is only +0.08).
  At the subject level, all 15 VWFA-2 RDM tests are significant.
- **Prediction levels** are similar to the original; no ROI differs significantly (Welch p ≥ 0.06). For example, FFA-1 0.44 vs. 0.47, EBA 0.44 vs. 0.45, PPA 0.38 vs. 0.46. The baseline models' RDM scores are lower than in the original (e.g. untrained FFA-1 0.03 vs. 0.07), so the contrastive model's advantage is the same size or larger.
- **Per subject (permutation tests):**

| ROI | Contrastive vs. | sub-01 | sub-03 | sub-05 | sub-06 | sub-07 |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | +0.32 (0.38 vs 0.06) | +0.45 (0.49 vs 0.04) | +0.41 (0.43 vs 0.02) | +0.42 (0.45 vs 0.03) | +0.41 (0.43 vs 0.02) |
| FFA-1 | GistPC | +0.35 (0.38 vs 0.04) | +0.47 (0.49 vs 0.03) | +0.40 (0.43 vs 0.03) | +0.43 (0.45 vs 0.02) | +0.41 (0.43 vs 0.02) |
| FFA-1 | Gabor | +0.37 (0.38 vs 0.02) | +0.47 (0.49 vs 0.02) | +0.41 (0.43 vs 0.02) | +0.43 (0.45 vs 0.02) | +0.42 (0.43 vs 0.01) |
| FFA-1 | Face-trained model | +0.26 (0.38 vs 0.12) | +0.38 (0.49 vs 0.12) | +0.32 (0.43 vs 0.11) | +0.34 (0.45 vs 0.11) | +0.34 (0.43 vs 0.09) |
| PPA | Untrained | +0.36 (0.38 vs 0.02) | +0.36 (0.35 vs -0.00) | +0.31 (0.30 vs -0.01) | +0.48 (0.49 vs 0.01) | +0.38 (0.38 vs 0.00) |
| PPA | GistPC | +0.32 (0.38 vs 0.06) | +0.29 (0.35 vs 0.06) | +0.25 (0.30 vs 0.05) | +0.46 (0.49 vs 0.04) | +0.35 (0.38 vs 0.02) |
| PPA | Gabor | +0.33 (0.38 vs 0.05) | +0.33 (0.35 vs 0.03) | +0.28 (0.30 vs 0.02) | +0.45 (0.49 vs 0.04) | +0.36 (0.38 vs 0.02) |
| EBA | Untrained | +0.36 (0.41 vs 0.05) | +0.39 (0.42 vs 0.03) | +0.41 (0.43 vs 0.02) | +0.43 (0.46 vs 0.03) | +0.45 (0.47 vs 0.02) |
| EBA | GistPC | +0.36 (0.41 vs 0.05) | +0.37 (0.42 vs 0.05) | +0.41 (0.43 vs 0.02) | +0.44 (0.46 vs 0.02) | +0.44 (0.47 vs 0.03) |
| EBA | Gabor | +0.38 (0.41 vs 0.03) | +0.39 (0.42 vs 0.04) | +0.40 (0.43 vs 0.02) | +0.44 (0.46 vs 0.02) | +0.45 (0.47 vs 0.02) |
| VWFA-1 | Untrained | +0.27 (0.35 vs 0.08) | +0.34 (0.37 vs 0.03) | +0.24 (0.29 vs 0.06) | +0.26 (0.28 vs 0.02) | +0.39 (0.43 vs 0.04) |
| VWFA-1 | GistPC | +0.28 (0.35 vs 0.07) | +0.32 (0.37 vs 0.05) | +0.25 (0.29 vs 0.04) | +0.26 (0.28 vs 0.01) | +0.39 (0.43 vs 0.04) |
| VWFA-1 | Gabor | +0.31 (0.35 vs 0.04) | +0.34 (0.37 vs 0.03) | +0.26 (0.29 vs 0.03) | +0.27 (0.28 vs 0.00) | +0.40 (0.43 vs 0.03) |

p = 1.0 × 10⁻⁴ in every cell (all significant).

#### Finding R3: contrastive model vs. face-trained (VGGFace) model in face ROIs

| ROI | Metric | Original: r contrastive vs. face-trained, t(7), p_bonf(58) | Replication: r contrastive vs. face-trained, t(4), p_bonf(30), d_z | Subjects sig. (perm.) |
|---|---|---|---|---|
| FFA-1 | univariate | 0.58 vs. 0.32, 14.7, 9.5e-05 * | 0.67 vs. 0.41, 9.0, 0.025 *, 4.0 | 5/5 |
| FFA-2 | univariate | 0.62 vs. 0.33, 21.8, 6.3e-06 * | 0.71 vs. 0.40, 13.5, 0.005 *, 6.0 | 5/5 |
| OFA | univariate | 0.49 vs. 0.32, 10.5, 8.8e-04 * | 0.63 vs. 0.42, 5.1, 0.216, 2.3 | 5/5 |
| FFA-1 | RDM | 0.47 vs. 0.16, 29.3, 8.1e-07 * | 0.44 vs. 0.11, 18.0, 0.002 *, 8.0 | 5/5 |
| FFA-2 | RDM | 0.42 vs. 0.15, 10.6, 8.3e-04 * | 0.39 vs. 0.09, 20.8, 9.5e-04 *, 9.3 | 5/5 |
| OFA | RDM | 0.38 vs. 0.17, 9.9, 0.001 * | 0.41 vs. 0.13, 9.1, 0.024 *, 4.1 | 5/5 |

- **Result:** the contrastive model predicted the face ROIs better than the face-trained model in all 6 comparisons, in every subject.
- **One group test is not significant:** OFA univariate (d_z = 2.3). In this comparison the face-trained model's scores vary most between subjects.
- **Prediction levels:** the face-trained model predicts univariate profiles better in LAION than in NSD (FFA-1 0.41 vs. 0.32), but RDMs worse (0.11 vs. 0.16). The contrastive model's advantage is the same size as in the original or larger (replication: univariate +0.21 to +0.31, RDM +0.28 to +0.33; original: +0.17 to +0.29 and +0.21 to +0.31).

#### Plots

![Fig. 4 replication, univariate](outputs/figure_outputs/Figure4-Permutation-laion/permutation-best-layers-veUnivar-paper-style.png)

**Fig. 4 replication: univariate profile prediction** (`outputs/figure_outputs/Figure4-Permutation-laion/permutation-best-layers-veUnivar-paper-style.png`). Layout as in the paper's Fig. 4, for its four example ROIs (FFA-1, PPA, EBA, VWFA-1).
- **Bars and dots:** the bars show each model's test score at its best layer (chosen on the validation set), averaged over the 5 subjects. Dots are single subjects.
- **Models:** the contrastive bar is drawn in the ROI's domain colour. The face-trained model (dashed outline) is fitted only in face ROIs.
- **Grey band:** the range of the subjects' noise ceilings.
- **Brackets:** each one shows in how many subjects the contrastive model beats that alternative in the subject-level permutation test (Bonferroni over 30 tests). All 13 comparisons are 5/5.

![Fig. 4 replication, RDM](outputs/figure_outputs/Figure4-Permutation-laion/permutation-best-layers-veRSA-paper-style.png)

**Fig. 4 replication: multivariate RDM prediction** (`outputs/figure_outputs/Figure4-Permutation-laion/permutation-best-layers-veRSA-paper-style.png`). Same layout as the previous figure, for the correlation between predicted and measured RDMs. Again all brackets are 5/5. The RDM noise ceilings are lower and vary more between subjects than the univariate ones, and every model stays well below them.

![Original vs. replication, univariate](outputs/figure_outputs/Encoding-Comparison-laion/best-layers-veUnivar.png)

**Original vs. replication: univariate profile prediction** (`outputs/figure_outputs/Encoding-Comparison-laion/best-layers-veUnivar.png`). Best-layer scores from the authors' NSD outputs (light bars, 8 subjects) next to ours on LAION-fMRI (dark bars, 5 subjects), for the 8 ROIs present in both datasets. FBA (LAION only) and FBA-1, FBA-2 and OWFA (NSD only) are left out. Bars are means and dots are subjects. In both datasets the contrastive model scores highest in every ROI.

![Original vs. replication, RDM](outputs/figure_outputs/Encoding-Comparison-laion/best-layers-veRSA.png)

**Original vs. replication: multivariate RDM prediction** (`outputs/figure_outputs/Encoding-Comparison-laion/best-layers-veRSA.png`). Same comparison for RDM prediction.

**More plots in the supplementary material:** the two Fig. 4 plots with group t-test brackets, as in the paper (S3).

#### Interpretation

| Finding | Replicated? | Why |
|---|---|---|
| R1: univariate profile prediction | **fully** | The qualitative pattern is the same as in the original in every ROI. Effect sizes are as large or larger, and every subject shows the effect. |
| R2: multivariate RDM prediction | **fully** | The same pattern holds, and the only group-level failures are the same ones as in the original. |
| R3: contrastive vs. face-trained model in face ROIs | **fully** | The direction is the same in all comparisons and subjects. The one group-level miss is a power issue (n = 5, Bonferroni over 30 tests), not a reversal. |

---

## 4. Results of the generalization

### Methods

We repeated the Fig. 4 analysis on the [re:vision generalization methods](https://re-vision-initiative.org/generalization), using LAION-fMRI's predefined splits (`laion_fmri.splits`). Each subject's own image pool is used: 1,121 shared + 4,712 unique regular images, plus 371 shared OOD images. All Fig. 4 models are refit on each split's training images and tested on its held-out images.

| Method | Splits | Test set | Reported score |
|---|---|---|---|
| M1: within-distribution | `tau` | ~1,170 images far from their nearest training images | test score |
| M2: OOD clusters | `cluster_k5_0` … `cluster_k5_4` | one held-out CLIP k-means cluster (602–1,535 images, depending on subject and fold) | mean over 5 folds |
| M3: OOD images | `ood` | the 64 `unusual` OOD images (63 for sub-03, where one image has fewer than 4 trials) | test score |
| Baseline | `random_0` … `random_4` | a random fifth of the pool | mean over 5 folds |

The splits forced some changes compared with the replication:

- **Validation set.** The splits have no separate validation set. We hold out a seeded 20% of each split's training images (~930 images) for layer selection and fit on the remaining 80% (~3,700 images, vs. 1,000 in the replication).
- **Repetitions.** Every image is represented by its first 4 trials, so training and test images have the same noise level. As a result, test data are noisier than in the replication (4 vs. 12 trials). The mean noise ceilings drop:
  - univariate: from 0.88 (replication) to 0.77 (tau, random) and 0.72 (clusters)
  - RDM: from 0.79 to 0.59–0.64
- **GistPC.** The PCA is fit on the training images and applied to the test images. The original code fits a separate PCA per image set, which cannot work for a 64-image test set and leaves train and test PCs unaligned. This makes GistPC a much stronger baseline here.
- **Gabor.** Still OLS on 7,680 features. With ~3,700 training images the regression is closer to the point where the number of images equals the number of features, where the minimum-norm OLS solution predicts worst. This makes Gabor a weaker baseline here.
- **Unchanged:** subjects, ROIs, models, unit selection, penalties, outcome measures and statistics (group t-tests with 30-test Bonferroni, and per-subject permutation tests). For the fold-based methods, the permutation statistic is the fold-averaged difference, and its null is the average of independent per-fold nulls.

### Results

The same outcome measures as in Section 3, for every method. Group t-tests are paired across the 5 subjects with Bonferroni over 30 tests. Effect sizes are medians across the comparisons that make up the finding. Per-comparison t and p values are in `outputs/analysis_outputs/generalization_comparison-laion/contrastive-ttests.csv`, and per-ROI subject counts and differences in Supplementary S6.

| Finding | Measure | Replication | M1: tau | M2: held-out clusters | M3: OOD "unusual" | Baseline: random |
|---|---|---|---|---|---|---|
| R1: univariate, vs. untrained / GistPC / Gabor | group t-tests significant | 25/27 | 25/27 | 25/27 | 18/27 | 26/27 |
|  | subject-level tests significant | 135/135 | 135/135 | 135/135 | 57/135 | 135/135 |
|  | median Cohen's d_z | 7.9 | 8.3 | 9.5 | 3.9 | 10.9 |
|  | median r(contr.) − r(alt.) | +0.48 | +0.38 | +0.32 | +0.41 | +0.37 |
| R2: RDM, vs. untrained / GistPC / Gabor | group t-tests significant | 24/27 | 23/27 | 24/27 | 15/27 | 24/27 |
|  | subject-level tests significant | 135/135 | 135/135 | 135/135 | 74/135 | 135/135 |
|  | median Cohen's d_z | 6.4 | 6.0 | 6.1 | 3.5 | 6.6 |
|  | median r(contr.) − r(alt.) | +0.35 | +0.28 | +0.23 | +0.22 | +0.27 |
| R3: vs. face-trained model (face ROIs, both metrics) | group t-tests significant | 5/6 | 6/6 | 6/6 | 4/6 | 6/6 |
|  | subject-level tests significant | 30/30 | 30/30 | 30/30 | 14/30 | 30/30 |
|  | median Cohen's d_z | 5.1 | 8.3 | 5.9 | 3.5 | 5.8 |
|  | median r(contr.) − r(alt.) | +0.29 | +0.25 | +0.25 | +0.32 | +0.25 |

**Significance counts per metric**

| Condition | Univariate: group t-tests sig. | Univariate: subject-level perm. tests sig. | RDM: group t-tests sig. | RDM: subject-level perm. tests sig. |
|---|---|---|---|---|
| Original (NSD) | 35/36 | – | 36/36 | – |
| Replication (LAION) | 27/30 | 150/150 | 27/30 | 150/150 |
| M1: tau split | 28/30 | 150/150 | 26/30 | 150/150 |
| M2: held-out clusters (5 folds) | 28/30 | 150/150 | 27/30 | 150/150 |
| M3: OOD "unusual" (64 imgs) | 19/30 | 64/150 | 18/30 | 81/150 |
| Baseline: random 5-fold | 29/30 | 150/150 | 27/30 | 150/150 |

The original row uses the notebook's 36-test correction; with the published 58-test correction it is 34/36 (univariate) and 32/36 (RDM). The subject-level permutation tests were significant for every subject and comparison in M1, M2 and the baseline:

- tau and random: every p = 1.0 × 10⁻⁴
- clusters: every p ≤ 2.0 × 10⁻⁴

**Contrastive model scores (four example ROIs, univariate)**

Mean ± SD across subjects. Δ = change from the replication, with a paired t-test across the same 5 subjects.

| ROI | Model | Original (NSD) | Replication (LAION) | M1: tau split | M2: held-out clusters (5 folds) | M3: OOD "unusual" (64 imgs) | Baseline: random 5-fold |
|---|---|---|---|---|---|---|---|
| FFA-1 | Contrastive | 0.58 ± 0.05 | 0.67 ± 0.04 | 0.62 ± 0.04 (Δ -0.05, p=7.7e-04) | 0.48 ± 0.04 (Δ -0.19, p=1.3e-04) | 0.52 ± 0.09 (Δ -0.15, p=0.007) | 0.62 ± 0.04 (Δ -0.06, p=1.5e-04) |
| FFA-1 | Untrained | 0.22 ± 0.04 | 0.20 ± 0.01 | 0.21 ± 0.02 | 0.13 ± 0.01 | 0.12 ± 0.12 | 0.22 ± 0.01 |
| FFA-1 | GistPC | 0.01 ± 0.09 | 0.03 ± 0.07 | 0.29 ± 0.02 | 0.16 ± 0.03 | -0.02 ± 0.05 | 0.27 ± 0.02 |
| FFA-1 | Gabor | 0.19 ± 0.06 | 0.14 ± 0.05 | 0.09 ± 0.02 | 0.05 ± 0.02 | 0.02 ± 0.10 | 0.08 ± 0.02 |
| FFA-1 | Face-trained model | 0.32 ± 0.03 | 0.41 ± 0.05 | 0.37 ± 0.03 | 0.22 ± 0.05 | 0.04 ± 0.16 | 0.34 ± 0.04 |
| PPA | Contrastive | 0.69 ± 0.05 | 0.67 ± 0.02 | 0.63 ± 0.03 (Δ -0.05, p=0.031) | 0.55 ± 0.03 (Δ -0.12, p=4.4e-04) | 0.72 ± 0.04 (Δ +0.05, p=0.029) | 0.64 ± 0.03 (Δ -0.04, p=0.054) |
| PPA | Untrained | 0.03 ± 0.04 | 0.05 ± 0.06 | 0.04 ± 0.04 | 0.05 ± 0.01 | -0.10 ± 0.11 | 0.06 ± 0.01 |
| PPA | GistPC | 0.02 ± 0.09 | 0.10 ± 0.13 | 0.42 ± 0.02 | 0.31 ± 0.03 | 0.46 ± 0.07 | 0.41 ± 0.02 |
| PPA | Gabor | 0.28 ± 0.05 | 0.22 ± 0.02 | 0.16 ± 0.03 | 0.09 ± 0.03 | 0.07 ± 0.15 | 0.13 ± 0.03 |
| EBA | Contrastive | 0.48 ± 0.05 | 0.62 ± 0.04 | 0.57 ± 0.04 (Δ -0.05, p=0.013) | 0.46 ± 0.04 (Δ -0.17, p=1.1e-05) | 0.51 ± 0.08 (Δ -0.12, p=0.014) | 0.57 ± 0.05 (Δ -0.05, p=0.001) |
| EBA | Untrained | 0.18 ± 0.06 | 0.14 ± 0.02 | 0.18 ± 0.03 | 0.11 ± 0.01 | 0.10 ± 0.10 | 0.18 ± 0.03 |
| EBA | GistPC | -0.00 ± 0.03 | -0.02 ± 0.05 | 0.30 ± 0.03 | 0.17 ± 0.01 | -0.08 ± 0.07 | 0.29 ± 0.02 |
| EBA | Gabor | 0.13 ± 0.05 | 0.16 ± 0.04 | 0.09 ± 0.04 | 0.05 ± 0.02 | 0.04 ± 0.08 | 0.08 ± 0.01 |
| VWFA-1 | Contrastive | 0.28 ± 0.10 | 0.47 ± 0.05 | 0.42 ± 0.05 (Δ -0.05, p=0.044) | 0.30 ± 0.06 (Δ -0.17, p=0.004) | 0.18 ± 0.10 (Δ -0.29, p=0.008) | 0.41 ± 0.05 (Δ -0.07, p=0.030) |
| VWFA-1 | Untrained | 0.08 ± 0.07 | 0.18 ± 0.04 | 0.17 ± 0.03 | 0.12 ± 0.04 | 0.17 ± 0.04 | 0.18 ± 0.04 |
| VWFA-1 | GistPC | 0.02 ± 0.08 | 0.07 ± 0.07 | 0.21 ± 0.07 | 0.14 ± 0.06 | 0.06 ± 0.11 | 0.21 ± 0.06 |
| VWFA-1 | Gabor | 0.07 ± 0.06 | 0.10 ± 0.08 | 0.05 ± 0.03 | 0.04 ± 0.02 | 0.02 ± 0.06 | 0.06 ± 0.02 |

**Contrastive model scores (four example ROIs, RDM)**

| ROI | Model | Original (NSD) | Replication (LAION) | M1: tau split | M2: held-out clusters (5 folds) | M3: OOD "unusual" (64 imgs) | Baseline: random 5-fold |
|---|---|---|---|---|---|---|---|
| FFA-1 | Contrastive | 0.47 ± 0.06 | 0.44 ± 0.04 | 0.38 ± 0.06 (Δ -0.06, p=0.011) | 0.30 ± 0.04 (Δ -0.14, p=3.5e-05) | 0.28 ± 0.05 (Δ -0.16, p=6.2e-04) | 0.37 ± 0.05 (Δ -0.07, p=0.001) |
| FFA-1 | Untrained | 0.07 ± 0.02 | 0.03 ± 0.02 | 0.05 ± 0.02 | 0.02 ± 0.01 | 0.02 ± 0.04 | 0.05 ± 0.01 |
| FFA-1 | GistPC | 0.02 ± 0.01 | 0.03 ± 0.01 | 0.07 ± 0.01 | 0.03 ± 0.01 | 0.04 ± 0.02 | 0.07 ± 0.01 |
| FFA-1 | Gabor | 0.04 ± 0.01 | 0.02 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.01 ± 0.00 |
| FFA-1 | Face-trained model | 0.16 ± 0.05 | 0.11 ± 0.01 | 0.11 ± 0.02 | 0.04 ± 0.01 | 0.04 ± 0.01 | 0.10 ± 0.01 |
| PPA | Contrastive | 0.46 ± 0.03 | 0.38 ± 0.07 | 0.37 ± 0.05 (Δ -0.01, p=0.610) | 0.30 ± 0.03 (Δ -0.09, p=0.013) | 0.35 ± 0.10 (Δ -0.04, p=0.176) | 0.37 ± 0.04 (Δ -0.02, p=0.387) |
| PPA | Untrained | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.01 | -0.01 ± 0.03 | 0.01 ± 0.00 |
| PPA | GistPC | 0.04 ± 0.01 | 0.05 ± 0.02 | 0.14 ± 0.02 | 0.07 ± 0.02 | 0.15 ± 0.04 | 0.14 ± 0.02 |
| PPA | Gabor | 0.08 ± 0.02 | 0.03 ± 0.01 | 0.02 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| EBA | Contrastive | 0.45 ± 0.05 | 0.44 ± 0.03 | 0.37 ± 0.03 (Δ -0.07, p=9.9e-04) | 0.25 ± 0.01 (Δ -0.18, p=5.9e-05) | 0.24 ± 0.02 (Δ -0.20, p=1.5e-04) | 0.34 ± 0.02 (Δ -0.10, p=2.5e-04) |
| EBA | Untrained | 0.07 ± 0.02 | 0.03 ± 0.01 | 0.05 ± 0.01 | 0.00 ± 0.01 | 0.07 ± 0.04 | 0.05 ± 0.01 |
| EBA | GistPC | 0.03 ± 0.00 | 0.03 ± 0.01 | 0.10 ± 0.02 | 0.05 ± 0.02 | 0.05 ± 0.03 | 0.10 ± 0.02 |
| EBA | Gabor | 0.05 ± 0.01 | 0.02 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.00 |
| VWFA-1 | Contrastive | 0.41 ± 0.10 | 0.35 ± 0.06 | 0.29 ± 0.08 (Δ -0.05, p=0.057) | 0.22 ± 0.05 (Δ -0.13, p=0.002) | 0.18 ± 0.06 (Δ -0.17, p=0.009) | 0.28 ± 0.06 (Δ -0.07, p=0.024) |
| VWFA-1 | Untrained | 0.07 ± 0.03 | 0.04 ± 0.03 | 0.05 ± 0.03 | 0.03 ± 0.03 | 0.06 ± 0.03 | 0.06 ± 0.03 |
| VWFA-1 | GistPC | 0.02 ± 0.01 | 0.04 ± 0.02 | 0.09 ± 0.03 | 0.05 ± 0.03 | 0.07 ± 0.03 | 0.09 ± 0.03 |
| VWFA-1 | Gabor | 0.04 ± 0.02 | 0.03 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.03 | 0.01 ± 0.01 |

All ROIs and every comparison, with subject counts per method, are in Supplementary S6.

### Comparison with the replication

**What stays the same.** In M1 (tau), M2 (held-out clusters) and the random baseline, the contrastive model beats the untrained, GistPC, Gabor and face-trained models in every ROI and every subject (150/150 subject-level tests per metric and method). The group t-tests give the same picture as the replication (26–29 of 30 significant).

- The RDM group tests that fail are again VWFA-2. In tau, OPA vs. GistPC also fails.
- The univariate group tests that fail are vs. GistPC: OFA and VWFA-1 in tau, OFA and VWFA-2 in clusters, OFA in random. All of these are still significant in 5/5 subjects.

**What changes in performance.**

- **Contrastive model scores drop.** Compared with the replication, the drop is:

  | Method | Univariate | RDM |
  |---|---|---|
  | M1: tau | 0.05–0.06 | 0.01–0.07 |
  | Random baseline | 0.04–0.07 | 0.02–0.10 |
  | M2: clusters | 0.12–0.22 | 0.08–0.18 |

  Tau and random drop by the same amount. So the tau drop is explained by the noisier 4-trial test data (and the different validation set), not by the distance between training and test images. Held-out clusters cost a further ~0.1, a real distribution-shift effect. Still, the contrastive model on held-out clusters scores higher than the best alternative model does in the replication (e.g. FFA-1 univariate 0.48 vs. 0.41 for the face-trained model).
- **The advantage over GistPC shrinks** because GistPC is a stronger baseline here (see Methods). GistPC's univariate scores rise from −0.02–0.10 to 0.16–0.42 in tau, so the contrastive advantage drops from 0.35–0.68 to 0.18–0.38. It is still significant in all subjects.
- **The advantage over Gabor stays the same or grows**, because Gabor gets weaker.

**OOD images (M3) break the pattern in part.** The test set is only 64 `unusual` images, and its noise ceilings vary enormously (univariate 0.02–0.92 across subjects × ROIs).

- **Significance:** 64/150 (univariate) and 81/150 (RDM) subject-level tests are significant, and 19/30 and 18/30 group tests.
- **Direction:** the contrastive model still scores higher than the alternative in 292 of 300 subject-level comparisons. All 8 reversals are univariate comparisons in VWFA-1/VWFA-2. In VWFA-1, the untrained network does as well as the contrastive model (0.17 vs. 0.18).
- **Where it holds:** PPA and FFA-2 keep a significant contrastive advantage in most comparisons. PPA's contrastive univariate score is even higher than in the replication (0.72).
- **Face-trained model:** it fails on OOD images (univariate FFA-1 0.04 ± 0.16, FFA-2 0.07 ± 0.17, OFA 0.02 ± 0.15). Its gap to the contrastive model therefore grows (FFA-1 +0.48), but with 64 images it reaches significance in only 2/5 (FFA-1) and 1/5 (OFA) subjects.

**Plots**

![Significance overview](outputs/figure_outputs/Generalization-Comparison-laion/significance-overview.png)

**Significance of every comparison under every condition** (`outputs/figure_outputs/Generalization-Comparison-laion/significance-overview.png`).
- **Layout:** one row per ROI and alternative model, and one column per condition: the original (NSD), the replication (LAION), the three generalization methods and the random 5-fold baseline. Univariate is on the left, RDM on the right.
- **Cells:** the number of subjects (out of 5) whose permutation test favours the contrastive model. The colour shows the same fraction.
- **Stars:** \* = significant group t-test (Bonferroni).
- **Original:** it has only group tests (grey cells), and FBA does not exist in NSD.
- **What it shows:** the pattern holds in every condition except the OOD images. There the counts drop, most in OFA and the word-selective ROIs (VWFA-1, VWFA-2), and in some comparisons in OPA, EBA and FBA.

![Best-layer scores per condition, univariate](outputs/figure_outputs/Generalization-Comparison-laion/best-layers-veUnivar.png)

**Best-layer scores per condition: univariate profile prediction** (`outputs/figure_outputs/Generalization-Comparison-laion/best-layers-veUnivar.png`).
- **What is plotted:** every model's best-layer test score in every ROI, with one bar per condition. The conditions are the original (NSD, light grey), the replication (LAION, dark grey), the tau split (blue), held-out clusters (orange), the OOD "unusual" images (green) and the random 5-fold baseline (yellow). Bars are means across subjects and dots are subjects.
- **What it shows:** absolute scores drop for the held-out clusters, and the face-trained model collapses on the OOD images. Within every condition, the contrastive model still has the highest mean score in every ROI. Its narrowest margin is on the OOD images in VWFA-1 (0.18 vs. 0.17 for the untrained model).

![Best-layer scores per condition, RDM](outputs/figure_outputs/Generalization-Comparison-laion/best-layers-veRSA.png)

**Best-layer scores per condition: multivariate RDM prediction** (`outputs/figure_outputs/Generalization-Comparison-laion/best-layers-veRSA.png`). Same plot for RDM prediction. Here too the contrastive model has the highest mean score in every ROI and condition.

**More plots in Supplementary S6:**
- the paper-style Fig. 4 plots for each method (tau, clusters, OOD, random baseline; univariate and RDM)
- the contrastive advantage per condition

### Interpretation

| Finding | M1: within-distribution (tau) | M2: held-out clusters | M3: OOD images (`unusual`) |
|---|---|---|---|
| R1: univariate profile prediction | **fully** | **fully** | **partially** |
| R2: multivariate RDM prediction | **fully** | **fully** | **partially** |
| R3: contrastive vs. face-trained model in face ROIs | **fully** | **fully** | **mostly** |

- **M1 and M2, all findings (fully):** the pattern holds in every subject, and the group-test counts are close to the replication's. For tau, scores drop by the same small amount as for the random-split baseline. For held-out clusters, they drop by 0.08–0.22.
- **M3, R1 (partially):** only 57/135 subject-level and 18/27 group tests are significant. The pattern fails in the word-selective ROIs, where all 8 reversals occur. In these ROIs the univariate noise ceilings on the OOD images are also very low (VWFA-1: mean 0.34, range 0.02–0.47; VWFA-2: 0.42; vs. 0.67 and 0.68 on the tau split). So the measured responses to these images are themselves unreliable there.
- **M3, R2 (partially):** the contrastive model scores higher in every subject and comparison, but only 74/135 subject-level and 15/27 group tests are significant. The RDM noise ceilings barely change, so the drop in significance mainly reflects the small 64-image test set.
- **M3, R3 (mostly):** the face-trained model fails on the OOD images, so the contrastive advantage grows (median +0.32 vs. +0.29 in the replication) and holds in every subject. With 64 images, however, only 14/30 subject-level and 4/6 group tests are significant.

---

## 5. Conclusion

**Overall, the original interpretation remains valid: mostly**.

On new subjects, new images and a new scanner dataset, the paper's main fMRI claim replicates: units that a self-supervised contrastive model develops for faces, bodies, scenes and words predict the matching category-selective regions far better than untrained, low-level (GistPC, Gabor) and face-trained models.

- The effect is present in every subject and every ROI at the subject level.
- The group-level counts are almost the same as in the original (25/27 and 24/27 vs. 31/33 and 29/33).
- Even the comparisons that fail at the group level line up with the original (VWFA-2 RDM).
- The result also holds when the test images are far from the training images or come from a held-out semantic cluster.

We rate the overall conclusion "mostly" rather than "fully" for three reasons:

1. On a small set of unusual OOD images the advantage is only partly reliable, and it disappears in VWFA for univariate profiles.
2. We tested the comparisons in Fig. 4. We did not test the comparisons with other trained models (IPCL, category-supervised AlexNet) that went into the published 58-test correction. Our replication therefore supports "contrastive units beat untrained, low-level and face-trained models", but it does not test whether the contrastive objective specifically matters.
3. The model-only findings (Figs. 1, 2 and 5: emergence, lesions, category axes in PC space) were reproduced computationally (Supplementary S1) but cannot be tested with fMRI data.

**Intuition for why things replicated or not.**

- **Why the main effect replicates:** the effects are very large (d_z mostly > 4), so even 5 subjects give clear results. Our pipeline is the authors' own code. LAION-fMRI is similar to NSD in design: natural images, many repetitions per image, and comparable localizer-defined category-selective ROIs.
- **Why univariate scores are higher than in NSD:** probably because the test responses are averaged over 12 instead of 3 repetitions, and the training responses over 4 instead of 3.
- **Why the group-level misses happen:** they reflect power. With 5 subjects and Bonferroni over 30 tests, t has to exceed 7.5. VWFA-2 combines the least reliable data (lowest noise ceilings) with the largest between-subject variance in both datasets.
- **Why OOD is weaker:** a correlation computed over 64 images is noisy, and the noise ceilings for this test set are very variable. The `unusual` images are also far from the distribution the readout weights were trained on.

---

## 6. Limitations

- **Number of subjects.** 5 subjects (LAION-fMRI) instead of 8. Group t-tests with df = 4 and Bonferroni correction have low power. We added subject-level permutation tests for this reason, but they are not part of the original analysis.
- **ROI set.** LAION-fMRI has a single FBA and no OWFA, so these ROIs cannot be compared directly with the original FBA-1/FBA-2/OWFA. The Bonferroni count changes from 36 to 30.
- **Different data.** The stimuli and the numbers of repetitions differ (4/4/12 vs. 3/3/3 for training/validation/test; 866 vs. 515 test images). The 12-rep test set gives higher noise ceilings than NSD's 3-rep test set, so absolute scores are not directly comparable. The original GSN noise ceilings are not published, so we could not compare noise ceilings.
- **ncsnr.** The voxel filter (ncsnr > 0.3) uses ncsnr recovered from LAION-fMRI's `Noiseceiling4rep` map, not the GLMsingle ncsnr used for NSD.
- **Stimulus size.** Stimuli were downsampled from 1000 × 1000 to 425 × 425 to match the NSD image size the Gabor/GIST filter bank was built for. The DNNs resize to 224 anyway.
- **Untrained network.** We initialize the untrained network with a fixed seed so the permutation tests can refit the same network. The original drew a new random network in every run. As in the original, its "selective units" are loaded from the localizer run, which used a different random draw. In both studies, the selected units are therefore not the selective units of the network that is actually fit.
- **GSN.** We used the public GSN with our bug fixes, not the authors' unreleased version.
- **GistPC quirk kept.** In the replication, GistPC keeps the original's separate PCA per image set, which leaves train and test PCs unaligned. GistPC is therefore a weak baseline in both the original and the replication. In the generalization the PCA is aligned, and GistPC becomes much stronger.
- **Models not tested.** We did not run the IPCL and supervised AlexNet comparisons on LAION-fMRI.
- **Generalization design.**
  - Layer selection uses 20% of each split's training images instead of a separate validation set.
  - All images use 4-trial averages, which lowers the noise ceilings.
  - The OOD test set has only 64 images.
  - The Gabor baseline is weaker and the GistPC baseline stronger than in the replication, for the reasons given in Section 4.

---

## 7. Supplementary material

### S1. Computational reproduction of the model-side findings (Figs. 1, 2, 5)

These analyses do not involve fMRI data. We reran the authors' code and compared the results with the files the authors published on Dataverse.

- **Fig. 1, selective units.** Our localizer results for the Barlow Twins AlexNet (vpnl-floc, FDR p < .05) match the authors' published unit masks:
  - Per layer and domain, the Jaccard overlap is ≥ 0.9987, and 152 of 168 layer × domain masks are identical.
  - The others differ by at most a few units.
  - Unit t-values correlate at r ≥ 0.9999.
  - Table: `outputs/analysis_outputs/selective_units_comparison/alexnet-barlow-twins_vpnl-floc_FDR-05.csv`; figure: `outputs/figure_outputs/Selective-Units-Comparison/`.

  Selective units in fc6 (4,096 units), as in Fig. 1B of the paper. The counts are identical in our masks and in the authors' published masks. No unit is selective for more than one domain, so the five domains together cover 42.7% of fc6.

  | Domain | Selective fc6 units | % of fc6 |
  |---|---|---|
  | faces | 686 | 16.7 |
  | bodies | 140 | 3.4 |
  | scenes | 271 | 6.6 |
  | words | 365 | 8.9 |
  | objects | 288 | 7.0 |

  ![Fig. 1B reproduction: selective units per layer (conv1–conv5, fc6)](outputs/figure_outputs/Figure1-Categ-Selective-Units/fig1-selective-units.png)

- **Fig. 2, lesions.** The authors' ImageNet validation file is not public, so we rebuilt it (Supplementary S2). The correlation between the selective units' mean activation per ImageNet category and the accuracy change after lesioning them matches the paper (`outputs/analysis_outputs/2-Lesioning/selective_act_cost_r.csv`):

  | Domain (relu6) | Paper r | Reproduction r |
  |---|---|---|
  | faces | −0.61 | −0.61 |
  | bodies | −0.46 | −0.47 |
  | scenes | −0.67 | −0.67 |
  | words | −0.55 | −0.55 |

  ![Fig. 2D reproduction: change in top-5 accuracy after lesioning vs. selective units' mean relu6 activation per ImageNet category](outputs/figure_outputs/Figure2-Lesioning/fig2-lesioning-mean-activations.png)

  For the randomized-lesion control (random unit sets of matched size, 10 iterations), the mean top-5 accuracy cost per domain does not differ from the authors' published control (Welch p ≥ 0.07; `outputs/analysis_outputs/lesioning_comparison/randomized_costs.csv`; figure `outputs/figure_outputs/Lesioning-Comparison/readout_effect_randomized.png`).
- **Fig. 5, content channeling.** Panels A (MDS trajectories) and B (relu6 feature space with selective-unit arrows) were regenerated (`outputs/figure_outputs/Figure5-Content-Channeling/`). They are qualitative, and we did not compare them quantitatively.
  - Panel B was rebuilt from the paper's Methods, because the notebook only contains panel A.
  - With our activations, the paper's arrow scale factor makes the arrows ~300× too long, so the arrows are rescaled.

### S2. Rebuilt ImageNet validation set for the lesioning analysis (Fig. 2)

The lesioning analysis measures the model's per-category top-5 accuracy on the ImageNet-1k (ILSVRC2012) validation set (50,000 images, 50 per category). The authors' code reads this set from a preprocessed FFCV file, `imagenet1k_val_jpg_q100_s256_lmax512_crop_includes_index.ffcv`. Neither that file nor the code that wrote it is public. We rebuilt it from the raw validation images with `revision/scripts/make_imagenet_ffcv.py`.

**What we had to infer.** The preprocessing is reconstructed from the file name alone:

- `s256`: shortest side resized to 256 px (bilinear, antialiased).
- `lmax512` and `crop`: longest side center-cropped to at most 512 px. This only affects images with an aspect ratio above 2.
- `q100`: images stored as JPEG at quality 100.
- `includes_index`: besides image and label, the file stores the sample index and the original validation image number, because the authors' loaders expect four fields per sample.

Labels follow the standard ImageNet class order (sorted WordNet IDs). The authors' loader is unchanged: at load time it center-crops each image to 224 × 224 (crop ratio 224/256) and applies ImageNet normalization.

**Check against the authors' results.** The authors' published randomized-lesion results (Dataverse) include the unlesioned top-5 accuracy of every category. The rebuilt file does not reproduce them exactly, presumably because the resizing and JPEG encoding differ in detail, but it comes close:

| | Rebuilt file vs. authors' |
|---|---|
| Mean top-5 accuracy | 61.39% vs. 61.46% |
| Correlation of per-category accuracies | r = 0.995 |
| Categories with identical accuracy | 506 / 1000 |
| Largest per-category difference | 4 of 50 images |
| Randomized-lesion accuracy cost (Welch test per domain) | p ≥ 0.07 |

All lesioning results in S1 use this file.

### S3. Group-level results for all ROIs

"–" means the ROI does not exist in that dataset. The original uses 58-test Bonferroni (as published) and the replication 30-test Bonferroni. \* = significant.

**Univariate profile prediction**

| ROI | Contrastive vs. | r contrastive (orig / repl) | r alternative (orig / repl) | original: t (df), p_bonf(58) | replication: t (df), p_bonf(30), d_z | subjects sig. (perm.) |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | 0.58 / 0.67 | 0.22 / 0.20 | 20.9 (7), 8.3e-06 * | 24.0 (4), 5.4e-04 *, 10.7 | 5/5 |
| FFA-1 | GistPC | 0.58 / 0.67 | 0.01 / 0.03 | 15.6 (7), 6.2e-05 * | 22.9 (4), 6.4e-04 *, 10.3 | 5/5 |
| FFA-1 | Gabor | 0.58 / 0.67 | 0.19 / 0.14 | 17.2 (7), 3.2e-05 * | 16.3 (4), 0.002 *, 7.3 | 5/5 |
| FFA-1 | Face-trained model | 0.58 / 0.67 | 0.32 / 0.41 | 14.7 (7), 9.5e-05 * | 9.0 (4), 0.025 *, 4.0 | 5/5 |
| FFA-2 | Untrained | 0.62 / 0.71 | 0.23 / 0.18 | 23.7 (7), 3.5e-06 * | 32.5 (4), 1.6e-04 *, 14.5 | 5/5 |
| FFA-2 | GistPC | 0.62 / 0.71 | -0.01 / 0.03 | 21.4 (7), 7.1e-06 * | 39.5 (4), 7.4e-05 *, 17.6 | 5/5 |
| FFA-2 | Gabor | 0.62 / 0.71 | 0.20 / 0.13 | 26.6 (7), 1.6e-06 * | 30.8 (4), 2.0e-04 *, 13.8 | 5/5 |
| FFA-2 | Face-trained model | 0.62 / 0.71 | 0.33 / 0.40 | 21.8 (7), 6.3e-06 * | 13.5 (4), 0.005 *, 6.0 | 5/5 |
| OFA | Untrained | 0.49 / 0.63 | 0.22 / 0.24 | 14.6 (7), 9.8e-05 * | 9.7 (4), 0.019 *, 4.3 | 5/5 |
| OFA | GistPC | 0.49 / 0.63 | 0.10 / 0.02 | 10.2 (7), 0.001 * | 11.8 (4), 0.009 *, 5.3 | 5/5 |
| OFA | Gabor | 0.49 / 0.63 | 0.18 / 0.18 | 14.1 (7), 1.2e-04 * | 9.5 (4), 0.021 *, 4.2 | 5/5 |
| OFA | Face-trained model | 0.49 / 0.63 | 0.32 / 0.42 | 10.5 (7), 8.8e-04 * | 5.1 (4), 0.216, 2.3 | 5/5 |
| PPA | Untrained | 0.69 / 0.67 | 0.03 / 0.05 | 25.7 (7), 2.0e-06 * | 23.2 (4), 6.2e-04 *, 10.4 | 5/5 |
| PPA | GistPC | 0.69 / 0.67 | 0.02 / 0.10 | 16.8 (7), 3.7e-05 * | 9.7 (4), 0.019 *, 4.3 | 5/5 |
| PPA | Gabor | 0.69 / 0.67 | 0.28 / 0.22 | 18.5 (7), 1.9e-05 * | 59.3 (4), 1.5e-05 *, 26.5 | 5/5 |
| OPA | Untrained | 0.54 / 0.55 | 0.11 / 0.05 | 16.7 (7), 3.9e-05 * | 31.1 (4), 1.9e-04 *, 13.9 | 5/5 |
| OPA | GistPC | 0.54 / 0.55 | 0.04 / 0.10 | 8.7 (7), 0.003 * | 6.5 (4), 0.087, 2.9 | 5/5 |
| OPA | Gabor | 0.54 / 0.55 | 0.16 / 0.12 | 15.2 (7), 7.3e-05 * | 17.6 (4), 0.002 *, 7.9 | 5/5 |
| EBA | Untrained | 0.48 / 0.62 | 0.18 / 0.14 | 19.4 (7), 1.4e-05 * | 42.5 (4), 5.5e-05 *, 19.0 | 5/5 |
| EBA | GistPC | 0.48 / 0.62 | -0.00 / -0.02 | 19.5 (7), 1.4e-05 * | 28.1 (4), 2.9e-04 *, 12.5 | 5/5 |
| EBA | Gabor | 0.48 / 0.62 | 0.13 / 0.16 | 26.4 (7), 1.7e-06 * | 20.9 (4), 9.3e-04 *, 9.3 | 5/5 |
| FBA | Untrained | – / 0.62 | – / 0.17 | – | 22.7 (4), 6.7e-04 *, 10.1 | 5/5 |
| FBA | GistPC | – / 0.62 | – / -0.00 | – | 66.8 (4), 9.0e-06 *, 29.9 | 5/5 |
| FBA | Gabor | – / 0.62 | – / 0.13 | – | 15.2 (4), 0.003 *, 6.8 | 5/5 |
| FBA-1 | Untrained | 0.35 / – | 0.16 / – | 8.7 (5), 0.019 * | – | – |
| FBA-1 | GistPC | 0.35 / – | 0.04 / – | 8.3 (5), 0.024 * | – | – |
| FBA-1 | Gabor | 0.35 / – | 0.11 / – | 9.8 (5), 0.011 * | – | – |
| FBA-2 | Untrained | 0.49 / – | 0.16 / – | 12.0 (7), 3.8e-04 * | – | – |
| FBA-2 | GistPC | 0.49 / – | -0.02 / – | 11.6 (7), 4.7e-04 * | – | – |
| FBA-2 | Gabor | 0.49 / – | 0.16 / – | 16.5 (7), 4.2e-05 * | – | – |
| VWFA-1 | Untrained | 0.28 / 0.47 | 0.08 / 0.18 | 5.1 (7), 0.078 | 8.5 (4), 0.031 *, 3.8 | 5/5 |
| VWFA-1 | GistPC | 0.28 / 0.47 | 0.02 / 0.07 | 5.9 (7), 0.037 * | 7.4 (4), 0.052, 3.3 | 5/5 |
| VWFA-1 | Gabor | 0.28 / 0.47 | 0.07 / 0.10 | 9.1 (7), 0.002 * | 8.0 (4), 0.040 *, 3.6 | 5/5 |
| VWFA-2 | Untrained | 0.29 / 0.40 | 0.13 / 0.10 | 4.5 (7), 0.166 | 14.8 (4), 0.004 *, 6.6 | 5/5 |
| VWFA-2 | GistPC | 0.29 / 0.40 | -0.01 / 0.05 | 6.7 (7), 0.016 * | 10.4 (4), 0.014 *, 4.7 | 5/5 |
| VWFA-2 | Gabor | 0.29 / 0.40 | 0.09 / 0.06 | 8.6 (7), 0.003 * | 14.0 (4), 0.004 *, 6.3 | 5/5 |
| OWFA | Untrained | 0.35 / – | 0.25 / – | 5.7 (7), 0.043 * | – | – |
| OWFA | GistPC | 0.35 / – | 0.11 / – | 5.8 (7), 0.037 * | – | – |
| OWFA | Gabor | 0.35 / – | 0.16 / – | 15.5 (7), 6.5e-05 * | – | – |

**Multivariate RDM prediction**

| ROI | Contrastive vs. | r contrastive (orig / repl) | r alternative (orig / repl) | original: t (df), p_bonf(58) | replication: t (df), p_bonf(30), d_z | subjects sig. (perm.) |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | 0.47 / 0.44 | 0.07 / 0.03 | 22.4 (7), 5.1e-06 * | 19.0 (4), 0.001 *, 8.5 | 5/5 |
| FFA-1 | GistPC | 0.47 / 0.44 | 0.02 / 0.03 | 21.6 (7), 6.7e-06 * | 20.7 (4), 9.7e-04 *, 9.3 | 5/5 |
| FFA-1 | Gabor | 0.47 / 0.44 | 0.04 / 0.02 | 23.9 (7), 3.4e-06 * | 23.9 (4), 5.5e-04 *, 10.7 | 5/5 |
| FFA-1 | Face-trained model | 0.47 / 0.44 | 0.16 / 0.11 | 29.3 (7), 8.1e-07 * | 18.0 (4), 0.002 *, 8.0 | 5/5 |
| FFA-2 | Untrained | 0.42 / 0.39 | 0.06 / 0.02 | 9.9 (7), 0.001 * | 20.9 (4), 9.3e-04 *, 9.4 | 5/5 |
| FFA-2 | GistPC | 0.42 / 0.39 | 0.02 / 0.02 | 9.3 (7), 0.002 * | 21.5 (4), 8.3e-04 *, 9.6 | 5/5 |
| FFA-2 | Gabor | 0.42 / 0.39 | 0.03 / 0.01 | 9.8 (7), 0.001 * | 20.9 (4), 9.2e-04 *, 9.4 | 5/5 |
| FFA-2 | Face-trained model | 0.42 / 0.39 | 0.15 / 0.09 | 10.6 (7), 8.3e-04 * | 20.8 (4), 9.5e-04 *, 9.3 | 5/5 |
| OFA | Untrained | 0.38 / 0.41 | 0.09 / 0.05 | 9.7 (7), 0.001 * | 12.3 (4), 0.007 *, 5.5 | 5/5 |
| OFA | GistPC | 0.38 / 0.41 | 0.03 / 0.02 | 12.4 (7), 2.9e-04 * | 17.0 (4), 0.002 *, 7.6 | 5/5 |
| OFA | Gabor | 0.38 / 0.41 | 0.05 / 0.04 | 10.9 (7), 7.0e-04 * | 14.4 (4), 0.004 *, 6.4 | 5/5 |
| OFA | Face-trained model | 0.38 / 0.41 | 0.17 / 0.13 | 9.9 (7), 0.001 * | 9.1 (4), 0.024 *, 4.1 | 5/5 |
| PPA | Untrained | 0.46 / 0.38 | 0.01 / 0.00 | 45.0 (7), 4.1e-08 * | 13.6 (4), 0.005 *, 6.1 | 5/5 |
| PPA | GistPC | 0.46 / 0.38 | 0.04 / 0.05 | 38.0 (7), 1.3e-07 * | 9.5 (4), 0.020 *, 4.3 | 5/5 |
| PPA | Gabor | 0.46 / 0.38 | 0.08 / 0.03 | 34.9 (7), 2.4e-07 * | 12.1 (4), 0.008 *, 5.4 | 5/5 |
| OPA | Untrained | 0.38 / 0.32 | 0.02 / 0.01 | 23.0 (7), 4.3e-06 * | 8.9 (4), 0.026 *, 4.0 | 5/5 |
| OPA | GistPC | 0.38 / 0.32 | 0.05 / 0.05 | 17.5 (7), 2.9e-05 * | 7.9 (4), 0.041 *, 3.5 | 5/5 |
| OPA | Gabor | 0.38 / 0.32 | 0.07 / 0.03 | 21.4 (7), 7.1e-06 * | 9.1 (4), 0.024 *, 4.1 | 5/5 |
| EBA | Untrained | 0.45 / 0.44 | 0.07 / 0.03 | 23.2 (7), 4.0e-06 * | 26.0 (4), 3.9e-04 *, 11.6 | 5/5 |
| EBA | GistPC | 0.45 / 0.44 | 0.03 / 0.03 | 21.1 (7), 7.9e-06 * | 24.4 (4), 5.0e-04 *, 10.9 | 5/5 |
| EBA | Gabor | 0.45 / 0.44 | 0.05 / 0.02 | 21.8 (7), 6.2e-06 * | 28.6 (4), 2.7e-04 *, 12.8 | 5/5 |
| FBA | Untrained | – / 0.37 | – / 0.03 | – | 14.2 (4), 0.004 *, 6.4 | 5/5 |
| FBA | GistPC | – / 0.37 | – / 0.02 | – | 16.7 (4), 0.002 *, 7.5 | 5/5 |
| FBA | Gabor | – / 0.37 | – / 0.02 | – | 18.7 (4), 0.001 *, 8.4 | 5/5 |
| FBA-1 | Untrained | 0.40 / – | 0.08 / – | 17.7 (5), 6.1e-04 * | – | – |
| FBA-1 | GistPC | 0.40 / – | 0.03 / – | 18.9 (5), 4.5e-04 * | – | – |
| FBA-1 | Gabor | 0.40 / – | 0.04 / – | 23.0 (5), 1.7e-04 * | – | – |
| FBA-2 | Untrained | 0.36 / – | 0.06 / – | 11.2 (7), 5.8e-04 * | – | – |
| FBA-2 | GistPC | 0.36 / – | 0.02 / – | 11.1 (7), 6.3e-04 * | – | – |
| FBA-2 | Gabor | 0.36 / – | 0.03 / – | 11.0 (7), 6.5e-04 * | – | – |
| VWFA-1 | Untrained | 0.41 / 0.35 | 0.07 / 0.04 | 11.9 (7), 3.9e-04 * | 10.4 (4), 0.015 *, 4.6 | 5/5 |
| VWFA-1 | GistPC | 0.41 / 0.35 | 0.02 / 0.04 | 11.8 (7), 4.1e-04 * | 12.0 (4), 0.008 *, 5.4 | 5/5 |
| VWFA-1 | Gabor | 0.41 / 0.35 | 0.04 / 0.03 | 12.8 (7), 2.3e-04 * | 12.6 (4), 0.007 *, 5.6 | 5/5 |
| VWFA-2 | Untrained | 0.23 / 0.26 | 0.04 / 0.01 | 5.2 (7), 0.070 | 5.4 (4), 0.169, 2.4 | 5/5 |
| VWFA-2 | GistPC | 0.23 / 0.26 | 0.01 / 0.01 | 5.2 (7), 0.074 | 5.3 (4), 0.188, 2.4 | 5/5 |
| VWFA-2 | Gabor | 0.23 / 0.26 | 0.02 / 0.01 | 5.3 (7), 0.063 | 5.4 (4), 0.176, 2.4 | 5/5 |
| OWFA | Untrained | 0.26 / – | 0.07 / – | 5.5 (7), 0.051 | – | – |
| OWFA | GistPC | 0.26 / – | 0.03 / – | 6.5 (7), 0.019 * | – | – |
| OWFA | Gabor | 0.26 / – | 0.06 / – | 5.6 (7), 0.047 * | – | – |

**Fig. 4 replication with group t-test brackets (as in the paper)**

These are the Fig. 4 plots from Section 3, with the paper's significance brackets instead of subject counts. A bracket is drawn only where the contrastive model is significantly better at the group level (paired t-test across the 5 subjects, Bonferroni over 30 tests). The one missing bracket is univariate VWFA-1 vs. GistPC (p_bonf = 0.052). Otherwise the layout is the same as in Section 3.

![Fig. 4 replication with group t-tests, univariate](outputs/figure_outputs/Figure4-Encoding-laion/encoding-best-layers-veUnivar-paper-style.png)

![Fig. 4 replication with group t-tests, RDM](outputs/figure_outputs/Figure4-Encoding-laion/encoding-best-layers-veRSA-paper-style.png)

### S4. Subject-level permutation tests for all ROIs (replication)

Cells: r(contrastive) − r(alternative), with r(contrastive) vs. r(alternative) in brackets. Every p = 1.0 × 10⁻⁴ (Bonferroni-adjusted 0.003), so all 300 tests are significant. Raw table: `outputs/figure_outputs/Figure4-Permutation-laion/permutation-tests-summary.csv`.

**Univariate**

| ROI | Contrastive vs. | sub-01 | sub-03 | sub-05 | sub-06 | sub-07 |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | +0.44 (0.64 vs 0.20) | +0.48 (0.67 vs 0.19) | +0.48 (0.67 vs 0.19) | +0.44 (0.64 vs 0.20) | +0.55 (0.74 vs 0.20) |
| FFA-1 | GistPC | +0.68 (0.64 vs -0.04) | +0.54 (0.67 vs 0.13) | +0.64 (0.67 vs 0.03) | +0.66 (0.64 vs -0.02) | +0.70 (0.74 vs 0.04) |
| FFA-1 | Gabor | +0.47 (0.64 vs 0.17) | +0.50 (0.67 vs 0.17) | +0.48 (0.67 vs 0.19) | +0.56 (0.64 vs 0.07) | +0.64 (0.74 vs 0.10) |
| FFA-1 | Face-trained model | +0.25 (0.64 vs 0.39) | +0.24 (0.67 vs 0.43) | +0.19 (0.67 vs 0.48) | +0.28 (0.64 vs 0.35) | +0.37 (0.74 vs 0.37) |
| FFA-2 | Untrained | +0.50 (0.69 vs 0.18) | +0.58 (0.73 vs 0.16) | +0.53 (0.69 vs 0.17) | +0.48 (0.69 vs 0.21) | +0.53 (0.72 vs 0.19) |
| FFA-2 | GistPC | +0.69 (0.69 vs -0.01) | +0.62 (0.73 vs 0.11) | +0.68 (0.69 vs 0.01) | +0.73 (0.69 vs -0.04) | +0.67 (0.72 vs 0.05) |
| FFA-2 | Gabor | +0.52 (0.69 vs 0.17) | +0.59 (0.73 vs 0.14) | +0.54 (0.69 vs 0.15) | +0.61 (0.69 vs 0.09) | +0.62 (0.72 vs 0.10) |
| FFA-2 | Face-trained model | +0.28 (0.69 vs 0.41) | +0.33 (0.73 vs 0.40) | +0.24 (0.69 vs 0.45) | +0.31 (0.69 vs 0.38) | +0.37 (0.72 vs 0.34) |
| OFA | Untrained | +0.28 (0.57 vs 0.29) | +0.49 (0.70 vs 0.21) | +0.31 (0.62 vs 0.31) | +0.44 (0.62 vs 0.18) | +0.46 (0.65 vs 0.20) |
| OFA | GistPC | +0.76 (0.57 vs -0.19) | +0.54 (0.70 vs 0.16) | +0.48 (0.62 vs 0.14) | +0.71 (0.62 vs -0.09) | +0.59 (0.65 vs 0.07) |
| OFA | Gabor | +0.31 (0.57 vs 0.26) | +0.49 (0.70 vs 0.21) | +0.36 (0.62 vs 0.25) | +0.52 (0.62 vs 0.10) | +0.56 (0.65 vs 0.10) |
| OFA | Face-trained model | +0.11 (0.57 vs 0.46) | +0.21 (0.70 vs 0.49) | +0.14 (0.62 vs 0.48) | +0.25 (0.62 vs 0.37) | +0.35 (0.65 vs 0.30) |
| PPA | Untrained | +0.61 (0.70 vs 0.09) | +0.60 (0.67 vs 0.08) | +0.73 (0.67 vs -0.06) | +0.58 (0.66 vs 0.08) | +0.61 (0.67 vs 0.06) |
| PPA | GistPC | +0.67 (0.70 vs 0.03) | +0.42 (0.67 vs 0.26) | +0.45 (0.67 vs 0.22) | +0.69 (0.66 vs -0.03) | +0.67 (0.67 vs -0.00) |
| PPA | Gabor | +0.45 (0.70 vs 0.25) | +0.45 (0.67 vs 0.23) | +0.47 (0.67 vs 0.20) | +0.43 (0.66 vs 0.23) | +0.45 (0.67 vs 0.22) |
| OPA | Untrained | +0.48 (0.53 vs 0.05) | +0.47 (0.52 vs 0.05) | +0.49 (0.53 vs 0.05) | +0.53 (0.58 vs 0.05) | +0.55 (0.60 vs 0.04) |
| OPA | GistPC | +0.35 (0.53 vs 0.18) | +0.30 (0.52 vs 0.22) | +0.37 (0.53 vs 0.16) | +0.65 (0.58 vs -0.07) | +0.59 (0.60 vs 0.01) |
| OPA | Gabor | +0.41 (0.53 vs 0.12) | +0.41 (0.52 vs 0.11) | +0.40 (0.53 vs 0.13) | +0.41 (0.58 vs 0.16) | +0.53 (0.60 vs 0.06) |
| EBA | Untrained | +0.45 (0.59 vs 0.13) | +0.51 (0.65 vs 0.15) | +0.51 (0.67 vs 0.16) | +0.47 (0.61 vs 0.14) | +0.49 (0.60 vs 0.12) |
| EBA | GistPC | +0.65 (0.59 vs -0.06) | +0.62 (0.65 vs 0.03) | +0.71 (0.67 vs -0.04) | +0.67 (0.61 vs -0.06) | +0.57 (0.60 vs 0.03) |
| EBA | Gabor | +0.39 (0.59 vs 0.20) | +0.46 (0.65 vs 0.20) | +0.52 (0.67 vs 0.16) | +0.49 (0.61 vs 0.11) | +0.48 (0.60 vs 0.12) |
| FBA | Untrained | +0.38 (0.54 vs 0.16) | +0.48 (0.65 vs 0.17) | +0.46 (0.65 vs 0.19) | +0.42 (0.60 vs 0.18) | +0.50 (0.64 vs 0.15) |
| FBA | GistPC | +0.61 (0.54 vs -0.06) | +0.61 (0.65 vs 0.04) | +0.63 (0.65 vs 0.01) | +0.65 (0.60 vs -0.05) | +0.60 (0.64 vs 0.05) |
| FBA | Gabor | +0.36 (0.54 vs 0.18) | +0.48 (0.65 vs 0.17) | +0.51 (0.65 vs 0.14) | +0.51 (0.60 vs 0.08) | +0.54 (0.64 vs 0.10) |
| VWFA-1 | Untrained | +0.37 (0.54 vs 0.16) | +0.29 (0.43 vs 0.14) | +0.17 (0.41 vs 0.24) | +0.30 (0.48 vs 0.19) | +0.34 (0.50 vs 0.16) |
| VWFA-1 | GistPC | +0.55 (0.54 vs -0.01) | +0.28 (0.43 vs 0.14) | +0.30 (0.41 vs 0.11) | +0.37 (0.48 vs 0.12) | +0.51 (0.50 vs -0.01) |
| VWFA-1 | Gabor | +0.39 (0.54 vs 0.15) | +0.35 (0.43 vs 0.08) | +0.22 (0.41 vs 0.19) | +0.40 (0.48 vs 0.09) | +0.51 (0.50 vs -0.01) |
| VWFA-2 | Untrained | +0.33 (0.40 vs 0.06) | +0.29 (0.39 vs 0.10) | +0.23 (0.39 vs 0.16) | +0.28 (0.40 vs 0.12) | +0.34 (0.41 vs 0.07) |
| VWFA-2 | GistPC | +0.44 (0.40 vs -0.04) | +0.31 (0.39 vs 0.08) | +0.24 (0.39 vs 0.15) | +0.38 (0.40 vs 0.01) | +0.36 (0.41 vs 0.05) |
| VWFA-2 | Gabor | +0.29 (0.40 vs 0.11) | +0.36 (0.39 vs 0.03) | +0.31 (0.39 vs 0.08) | +0.32 (0.40 vs 0.08) | +0.43 (0.41 vs -0.02) |

**RDM**

| ROI | Contrastive vs. | sub-01 | sub-03 | sub-05 | sub-06 | sub-07 |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | +0.32 (0.38 vs 0.06) | +0.45 (0.49 vs 0.04) | +0.41 (0.43 vs 0.02) | +0.42 (0.45 vs 0.03) | +0.41 (0.43 vs 0.02) |
| FFA-1 | GistPC | +0.35 (0.38 vs 0.04) | +0.47 (0.49 vs 0.03) | +0.40 (0.43 vs 0.03) | +0.43 (0.45 vs 0.02) | +0.41 (0.43 vs 0.02) |
| FFA-1 | Gabor | +0.37 (0.38 vs 0.02) | +0.47 (0.49 vs 0.02) | +0.41 (0.43 vs 0.02) | +0.43 (0.45 vs 0.02) | +0.42 (0.43 vs 0.01) |
| FFA-1 | Face-trained model | +0.26 (0.38 vs 0.12) | +0.38 (0.49 vs 0.12) | +0.32 (0.43 vs 0.11) | +0.34 (0.45 vs 0.11) | +0.34 (0.43 vs 0.09) |
| FFA-2 | Untrained | +0.39 (0.42 vs 0.02) | +0.39 (0.40 vs 0.01) | +0.31 (0.33 vs 0.02) | +0.41 (0.43 vs 0.02) | +0.36 (0.37 vs 0.02) |
| FFA-2 | GistPC | +0.39 (0.42 vs 0.03) | +0.39 (0.40 vs 0.02) | +0.31 (0.33 vs 0.02) | +0.41 (0.43 vs 0.01) | +0.35 (0.37 vs 0.02) |
| FFA-2 | Gabor | +0.41 (0.42 vs 0.01) | +0.39 (0.40 vs 0.02) | +0.32 (0.33 vs 0.01) | +0.42 (0.43 vs 0.01) | +0.36 (0.37 vs 0.02) |
| FFA-2 | Face-trained model | +0.31 (0.42 vs 0.11) | +0.31 (0.40 vs 0.09) | +0.26 (0.33 vs 0.07) | +0.34 (0.43 vs 0.08) | +0.29 (0.37 vs 0.08) |
| OFA | Untrained | +0.30 (0.36 vs 0.07) | +0.41 (0.45 vs 0.04) | +0.29 (0.37 vs 0.07) | +0.41 (0.44 vs 0.02) | +0.42 (0.44 vs 0.02) |
| OFA | GistPC | +0.33 (0.36 vs 0.03) | +0.42 (0.45 vs 0.03) | +0.33 (0.37 vs 0.03) | +0.43 (0.44 vs 0.01) | +0.42 (0.44 vs 0.02) |
| OFA | Gabor | +0.31 (0.36 vs 0.06) | +0.41 (0.45 vs 0.05) | +0.31 (0.37 vs 0.05) | +0.42 (0.44 vs 0.02) | +0.42 (0.44 vs 0.02) |
| OFA | Face-trained model | +0.20 (0.36 vs 0.16) | +0.32 (0.45 vs 0.14) | +0.21 (0.37 vs 0.16) | +0.34 (0.44 vs 0.09) | +0.32 (0.44 vs 0.12) |
| PPA | Untrained | +0.36 (0.38 vs 0.02) | +0.36 (0.35 vs -0.00) | +0.31 (0.30 vs -0.01) | +0.48 (0.49 vs 0.01) | +0.38 (0.38 vs 0.00) |
| PPA | GistPC | +0.32 (0.38 vs 0.06) | +0.29 (0.35 vs 0.06) | +0.25 (0.30 vs 0.05) | +0.46 (0.49 vs 0.04) | +0.35 (0.38 vs 0.02) |
| PPA | Gabor | +0.33 (0.38 vs 0.05) | +0.33 (0.35 vs 0.03) | +0.28 (0.30 vs 0.02) | +0.45 (0.49 vs 0.04) | +0.36 (0.38 vs 0.02) |
| OPA | Untrained | +0.26 (0.28 vs 0.02) | +0.37 (0.37 vs 0.00) | +0.20 (0.22 vs 0.02) | +0.33 (0.33 vs 0.00) | +0.38 (0.38 vs 0.00) |
| OPA | GistPC | +0.19 (0.28 vs 0.09) | +0.30 (0.37 vs 0.07) | +0.18 (0.22 vs 0.04) | +0.30 (0.33 vs 0.03) | +0.35 (0.38 vs 0.03) |
| OPA | Gabor | +0.23 (0.28 vs 0.04) | +0.32 (0.37 vs 0.05) | +0.19 (0.22 vs 0.03) | +0.30 (0.33 vs 0.03) | +0.37 (0.38 vs 0.02) |
| EBA | Untrained | +0.36 (0.41 vs 0.05) | +0.39 (0.42 vs 0.03) | +0.41 (0.43 vs 0.02) | +0.43 (0.46 vs 0.03) | +0.45 (0.47 vs 0.02) |
| EBA | GistPC | +0.36 (0.41 vs 0.05) | +0.37 (0.42 vs 0.05) | +0.41 (0.43 vs 0.02) | +0.44 (0.46 vs 0.02) | +0.44 (0.47 vs 0.03) |
| EBA | Gabor | +0.38 (0.41 vs 0.03) | +0.39 (0.42 vs 0.04) | +0.40 (0.43 vs 0.02) | +0.44 (0.46 vs 0.02) | +0.45 (0.47 vs 0.02) |
| FBA | Untrained | +0.25 (0.29 vs 0.04) | +0.40 (0.40 vs 0.01) | +0.36 (0.38 vs 0.02) | +0.34 (0.36 vs 0.02) | +0.35 (0.40 vs 0.05) |
| FBA | GistPC | +0.27 (0.29 vs 0.02) | +0.38 (0.40 vs 0.02) | +0.34 (0.38 vs 0.04) | +0.34 (0.36 vs 0.02) | +0.38 (0.40 vs 0.02) |
| FBA | Gabor | +0.28 (0.29 vs 0.01) | +0.38 (0.40 vs 0.02) | +0.36 (0.38 vs 0.02) | +0.35 (0.36 vs 0.01) | +0.38 (0.40 vs 0.01) |
| VWFA-1 | Untrained | +0.27 (0.35 vs 0.08) | +0.34 (0.37 vs 0.03) | +0.24 (0.29 vs 0.06) | +0.26 (0.28 vs 0.02) | +0.39 (0.43 vs 0.04) |
| VWFA-1 | GistPC | +0.28 (0.35 vs 0.07) | +0.32 (0.37 vs 0.05) | +0.25 (0.29 vs 0.04) | +0.26 (0.28 vs 0.01) | +0.39 (0.43 vs 0.04) |
| VWFA-1 | Gabor | +0.31 (0.35 vs 0.04) | +0.34 (0.37 vs 0.03) | +0.26 (0.29 vs 0.03) | +0.27 (0.28 vs 0.00) | +0.40 (0.43 vs 0.03) |
| VWFA-2 | Untrained | +0.22 (0.24 vs 0.01) | +0.08 (0.08 vs 0.00) | +0.31 (0.33 vs 0.02) | +0.28 (0.28 vs -0.00) | +0.32 (0.34 vs 0.02) |
| VWFA-2 | GistPC | +0.23 (0.24 vs 0.01) | +0.07 (0.08 vs 0.01) | +0.32 (0.33 vs 0.01) | +0.28 (0.28 vs 0.00) | +0.33 (0.34 vs 0.01) |
| VWFA-2 | Gabor | +0.23 (0.24 vs 0.00) | +0.08 (0.08 vs 0.00) | +0.32 (0.33 vs 0.01) | +0.27 (0.28 vs 0.01) | +0.34 (0.34 vs 0.01) |

### S5. Noise ceilings (LAION-fMRI test set `shared-12rep`, GSN)

| ROI | Univariate NC: mean (range) | RDM NC: mean (range) |
|---|---|---|
| FFA-1 | 0.91 (0.88–0.93) | 0.82 (0.79–0.85) |
| FFA-2 | 0.92 (0.91–0.94) | 0.77 (0.74–0.79) |
| OFA | 0.91 (0.88–0.95) | 0.86 (0.82–0.91) |
| PPA | 0.89 (0.87–0.91) | 0.80 (0.71–0.85) |
| OPA | 0.83 (0.80–0.86) | 0.77 (0.72–0.81) |
| EBA | 0.91 (0.88–0.95) | 0.86 (0.84–0.87) |
| FBA | 0.91 (0.88–0.93) | 0.83 (0.81–0.85) |
| VWFA-1 | 0.85 (0.82–0.87) | 0.79 (0.66–0.86) |
| VWFA-2 | 0.79 (0.75–0.83) | 0.65 (0.39–0.79) |

### S6. Generalization: subject-level permutation counts and plots for all ROIs

Cells: subjects with a significant permutation test, out of 5 (mean r(contrastive) − r(alternative) in brackets). \* = significant group t-test (30-test Bonferroni).

**Univariate**

| ROI | Contrastive vs. | Replication (LAION) | M1: tau split | M2: held-out clusters (5 folds) | M3: OOD "unusual" (64 imgs) | Baseline: random 5-fold |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | 5/5 (+0.48) * | 5/5 (+0.42) * | 5/5 (+0.35) * | 2/5 (+0.40) * | 5/5 (+0.40) * |
| FFA-1 | GistPC | 5/5 (+0.64) * | 5/5 (+0.34) * | 5/5 (+0.32) * | 4/5 (+0.54) * | 5/5 (+0.34) * |
| FFA-1 | Gabor | 5/5 (+0.53) * | 5/5 (+0.53) * | 5/5 (+0.43) * | 4/5 (+0.50) * | 5/5 (+0.54) * |
| FFA-1 | Face-trained model | 5/5 (+0.27) * | 5/5 (+0.26) * | 5/5 (+0.26) * | 2/5 (+0.48) | 5/5 (+0.28) * |
| FFA-2 | Untrained | 5/5 (+0.52) * | 5/5 (+0.44) * | 5/5 (+0.37) * | 4/5 (+0.45) * | 5/5 (+0.43) * |
| FFA-2 | GistPC | 5/5 (+0.68) * | 5/5 (+0.38) * | 5/5 (+0.34) * | 5/5 (+0.62) * | 5/5 (+0.38) * |
| FFA-2 | Gabor | 5/5 (+0.58) * | 5/5 (+0.57) * | 5/5 (+0.43) * | 5/5 (+0.61) * | 5/5 (+0.57) * |
| FFA-2 | Face-trained model | 5/5 (+0.31) * | 5/5 (+0.30) * | 5/5 (+0.29) * | 4/5 (+0.54) * | 5/5 (+0.31) * |
| OFA | Untrained | 5/5 (+0.40) * | 5/5 (+0.31) * | 5/5 (+0.29) * | 0/5 (+0.27) * | 5/5 (+0.32) * |
| OFA | GistPC | 5/5 (+0.62) * | 5/5 (+0.24) | 5/5 (+0.26) | 1/5 (+0.35) | 5/5 (+0.27) |
| OFA | Gabor | 5/5 (+0.45) * | 5/5 (+0.47) * | 5/5 (+0.41) * | 2/5 (+0.41) * | 5/5 (+0.49) * |
| OFA | Face-trained model | 5/5 (+0.21) | 5/5 (+0.21) * | 5/5 (+0.22) * | 1/5 (+0.41) | 5/5 (+0.23) * |
| PPA | Untrained | 5/5 (+0.63) * | 5/5 (+0.59) * | 5/5 (+0.51) * | 5/5 (+0.82) * | 5/5 (+0.58) * |
| PPA | GistPC | 5/5 (+0.58) * | 5/5 (+0.21) * | 5/5 (+0.24) * | 3/5 (+0.27) * | 5/5 (+0.23) * |
| PPA | Gabor | 5/5 (+0.45) * | 5/5 (+0.46) * | 5/5 (+0.46) * | 5/5 (+0.65) * | 5/5 (+0.51) * |
| OPA | Untrained | 5/5 (+0.50) * | 5/5 (+0.45) * | 5/5 (+0.39) * | 4/5 (+0.55) * | 5/5 (+0.46) * |
| OPA | GistPC | 5/5 (+0.45) | 5/5 (+0.18) * | 5/5 (+0.20) * | 0/5 (+0.24) * | 5/5 (+0.20) * |
| OPA | Gabor | 5/5 (+0.43) * | 5/5 (+0.38) * | 5/5 (+0.37) * | 1/5 (+0.46) * | 5/5 (+0.41) * |
| EBA | Untrained | 5/5 (+0.49) * | 5/5 (+0.40) * | 5/5 (+0.35) * | 1/5 (+0.41) * | 5/5 (+0.40) * |
| EBA | GistPC | 5/5 (+0.64) * | 5/5 (+0.28) * | 5/5 (+0.29) * | 5/5 (+0.59) * | 5/5 (+0.28) * |
| EBA | Gabor | 5/5 (+0.47) * | 5/5 (+0.48) * | 5/5 (+0.40) * | 1/5 (+0.47) * | 5/5 (+0.49) * |
| FBA | Untrained | 5/5 (+0.45) * | 5/5 (+0.38) * | 5/5 (+0.29) * | 0/5 (+0.25) | 5/5 (+0.37) * |
| FBA | GistPC | 5/5 (+0.62) * | 5/5 (+0.29) * | 5/5 (+0.26) * | 2/5 (+0.47) * | 5/5 (+0.29) * |
| FBA | Gabor | 5/5 (+0.48) * | 5/5 (+0.48) * | 5/5 (+0.35) * | 2/5 (+0.44) | 5/5 (+0.47) * |
| VWFA-1 | Untrained | 5/5 (+0.29) * | 5/5 (+0.25) * | 5/5 (+0.18) * | 0/5 (+0.02) | 5/5 (+0.23) * |
| VWFA-1 | GistPC | 5/5 (+0.40) | 5/5 (+0.21) | 5/5 (+0.17) * | 0/5 (+0.12) | 5/5 (+0.20) * |
| VWFA-1 | Gabor | 5/5 (+0.37) * | 5/5 (+0.37) * | 5/5 (+0.27) * | 0/5 (+0.16) | 5/5 (+0.34) * |
| VWFA-2 | Untrained | 5/5 (+0.29) * | 5/5 (+0.22) * | 5/5 (+0.18) * | 0/5 (+0.17) | 5/5 (+0.22) * |
| VWFA-2 | GistPC | 5/5 (+0.35) * | 5/5 (+0.18) * | 5/5 (+0.13) | 0/5 (+0.10) | 5/5 (+0.17) * |
| VWFA-2 | Gabor | 5/5 (+0.34) * | 5/5 (+0.29) * | 5/5 (+0.22) * | 1/5 (+0.30) | 5/5 (+0.30) * |

**RDM**

| ROI | Contrastive vs. | Replication (LAION) | M1: tau split | M2: held-out clusters (5 folds) | M3: OOD "unusual" (64 imgs) | Baseline: random 5-fold |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | 5/5 (+0.40) * | 5/5 (+0.33) * | 5/5 (+0.28) * | 4/5 (+0.25) * | 5/5 (+0.31) * |
| FFA-1 | GistPC | 5/5 (+0.41) * | 5/5 (+0.31) * | 5/5 (+0.26) * | 4/5 (+0.24) * | 5/5 (+0.29) * |
| FFA-1 | Gabor | 5/5 (+0.42) * | 5/5 (+0.37) * | 5/5 (+0.29) * | 2/5 (+0.25) * | 5/5 (+0.36) * |
| FFA-1 | Face-trained model | 5/5 (+0.33) * | 5/5 (+0.27) * | 5/5 (+0.26) * | 4/5 (+0.23) * | 5/5 (+0.26) * |
| FFA-2 | Untrained | 5/5 (+0.37) * | 5/5 (+0.30) * | 5/5 (+0.25) * | 4/5 (+0.24) | 5/5 (+0.28) * |
| FFA-2 | GistPC | 5/5 (+0.37) * | 5/5 (+0.27) * | 5/5 (+0.24) * | 4/5 (+0.20) | 5/5 (+0.26) * |
| FFA-2 | Gabor | 5/5 (+0.38) * | 5/5 (+0.33) * | 5/5 (+0.26) * | 4/5 (+0.25) | 5/5 (+0.32) * |
| FFA-2 | Face-trained model | 5/5 (+0.30) * | 5/5 (+0.24) * | 5/5 (+0.24) * | 3/5 (+0.22) * | 5/5 (+0.23) * |
| OFA | Untrained | 5/5 (+0.37) * | 5/5 (+0.30) * | 5/5 (+0.26) * | 2/5 (+0.22) * | 5/5 (+0.29) * |
| OFA | GistPC | 5/5 (+0.39) * | 5/5 (+0.27) * | 5/5 (+0.24) * | 2/5 (+0.20) | 5/5 (+0.26) * |
| OFA | Gabor | 5/5 (+0.37) * | 5/5 (+0.37) * | 5/5 (+0.29) * | 2/5 (+0.24) | 5/5 (+0.36) * |
| OFA | Face-trained model | 5/5 (+0.28) * | 5/5 (+0.24) * | 5/5 (+0.23) * | 0/5 (+0.19) * | 5/5 (+0.23) * |
| PPA | Untrained | 5/5 (+0.38) * | 5/5 (+0.36) * | 5/5 (+0.29) * | 5/5 (+0.35) * | 5/5 (+0.36) * |
| PPA | GistPC | 5/5 (+0.33) * | 5/5 (+0.23) * | 5/5 (+0.22) * | 3/5 (+0.19) | 5/5 (+0.23) * |
| PPA | Gabor | 5/5 (+0.35) * | 5/5 (+0.36) * | 5/5 (+0.29) * | 5/5 (+0.33) * | 5/5 (+0.35) * |
| OPA | Untrained | 5/5 (+0.31) * | 5/5 (+0.28) * | 5/5 (+0.23) * | 3/5 (+0.25) * | 5/5 (+0.27) * |
| OPA | GistPC | 5/5 (+0.27) * | 5/5 (+0.17) | 5/5 (+0.15) * | 1/5 (+0.15) | 5/5 (+0.16) * |
| OPA | Gabor | 5/5 (+0.28) * | 5/5 (+0.28) * | 5/5 (+0.23) * | 5/5 (+0.26) * | 5/5 (+0.28) * |
| EBA | Untrained | 5/5 (+0.41) * | 5/5 (+0.33) * | 5/5 (+0.25) * | 0/5 (+0.17) * | 5/5 (+0.30) * |
| EBA | GistPC | 5/5 (+0.40) * | 5/5 (+0.27) * | 5/5 (+0.21) * | 4/5 (+0.19) * | 5/5 (+0.25) * |
| EBA | Gabor | 5/5 (+0.41) * | 5/5 (+0.36) * | 5/5 (+0.25) * | 3/5 (+0.24) * | 5/5 (+0.33) * |
| FBA | Untrained | 5/5 (+0.34) * | 5/5 (+0.26) * | 5/5 (+0.20) * | 3/5 (+0.22) * | 5/5 (+0.25) * |
| FBA | GistPC | 5/5 (+0.34) * | 5/5 (+0.22) * | 5/5 (+0.17) * | 4/5 (+0.22) * | 5/5 (+0.22) * |
| FBA | Gabor | 5/5 (+0.35) * | 5/5 (+0.29) * | 5/5 (+0.20) * | 4/5 (+0.26) * | 5/5 (+0.29) * |
| VWFA-1 | Untrained | 5/5 (+0.30) * | 5/5 (+0.24) * | 5/5 (+0.18) * | 0/5 (+0.12) * | 5/5 (+0.22) * |
| VWFA-1 | GistPC | 5/5 (+0.30) * | 5/5 (+0.21) * | 5/5 (+0.16) * | 1/5 (+0.11) | 5/5 (+0.19) * |
| VWFA-1 | Gabor | 5/5 (+0.32) * | 5/5 (+0.28) * | 5/5 (+0.21) * | 0/5 (+0.15) | 5/5 (+0.27) * |
| VWFA-2 | Untrained | 5/5 (+0.24) | 5/5 (+0.20) | 5/5 (+0.13) | 1/5 (+0.16) | 5/5 (+0.17) |
| VWFA-2 | GistPC | 5/5 (+0.25) | 5/5 (+0.18) | 5/5 (+0.12) | 3/5 (+0.17) | 5/5 (+0.16) |
| VWFA-2 | Gabor | 5/5 (+0.25) | 5/5 (+0.22) | 5/5 (+0.13) | 1/5 (+0.16) | 5/5 (+0.20) |

**M3 (OOD `unusual` images), per-subject results.** Cells: r(contrastive) − r(alternative), permutation p (unadjusted); \* = significant after Bonferroni (α = 0.0017).

Univariate:

| ROI | Contrastive vs. | sub-01 | sub-03 | sub-05 | sub-06 | sub-07 |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | +0.47, p=0.0002* | +0.31, p=0.0020 | +0.27, p=0.0377 | +0.39, p=0.0169 | +0.54, p=0.0001* |
| FFA-1 | GistPC | +0.55, p=0.0001* | +0.53, p=0.0001* | +0.54, p=0.0008* | +0.44, p=0.0051 | +0.64, p=0.0001* |
| FFA-1 | Gabor | +0.65, p=0.0001* | +0.46, p=0.0004* | +0.48, p=0.0145 | +0.41, p=0.0006* | +0.52, p=0.0016* |
| FFA-1 | Face-trained model | +0.41, p=0.0005* | +0.37, p=0.0042 | +0.37, p=0.0078 | +0.48, p=0.0021 | +0.75, p=0.0001* |
| FFA-2 | Untrained | +0.50, p=0.0002* | +0.39, p=0.0002* | +0.31, p=0.0110 | +0.53, p=0.0003* | +0.51, p=0.0001* |
| FFA-2 | GistPC | +0.68, p=0.0001* | +0.57, p=0.0001* | +0.57, p=0.0002* | +0.65, p=0.0001* | +0.66, p=0.0001* |
| FFA-2 | Gabor | +0.86, p=0.0001* | +0.52, p=0.0002* | +0.50, p=0.0016* | +0.57, p=0.0001* | +0.57, p=0.0009* |
| FFA-2 | Face-trained model | +0.42, p=0.0011* | +0.47, p=0.0006* | +0.39, p=0.0033 | +0.72, p=0.0001* | +0.69, p=0.0001* |
| OFA | Untrained | +0.16, p=0.1925 | +0.31, p=0.0036 | +0.23, p=0.0898 | +0.27, p=0.0442 | +0.36, p=0.0054 |
| OFA | GistPC | +0.11, p=0.2489 | +0.56, p=0.0003* | +0.26, p=0.0413 | +0.38, p=0.0058 | +0.45, p=0.0027 |
| OFA | Gabor | +0.38, p=0.0085 | +0.49, p=0.0001* | +0.35, p=0.0140 | +0.50, p=0.0002* | +0.34, p=0.0122 |
| OFA | Face-trained model | +0.24, p=0.1010 | +0.43, p=0.0018 | +0.35, p=0.0215 | +0.35, p=0.0092 | +0.65, p=0.0001* |
| PPA | Untrained | +0.90, p=0.0001* | +0.77, p=0.0001* | +0.82, p=0.0001* | +0.69, p=0.0001* | +0.94, p=0.0001* |
| PPA | GistPC | +0.28, p=0.0008* | +0.20, p=0.0065 | +0.28, p=0.0005* | +0.36, p=0.0011* | +0.22, p=0.0086 |
| PPA | Gabor | +0.54, p=0.0007* | +0.85, p=0.0001* | +0.78, p=0.0001* | +0.67, p=0.0009* | +0.44, p=0.0014* |
| OPA | Untrained | +0.63, p=0.0002* | +0.64, p=0.0002* | +0.47, p=0.0008* | +0.44, p=0.0043 | +0.59, p=0.0002* |
| OPA | GistPC | +0.24, p=0.0161 | +0.26, p=0.0293 | +0.23, p=0.0143 | +0.33, p=0.0087 | +0.14, p=0.1463 |
| OPA | Gabor | +0.38, p=0.0210 | +0.54, p=0.0026 | +0.61, p=0.0002* | +0.38, p=0.0152 | +0.37, p=0.0103 |
| EBA | Untrained | +0.45, p=0.0045 | +0.38, p=0.0050 | +0.58, p=0.0005* | +0.27, p=0.0482 | +0.38, p=0.0245 |
| EBA | GistPC | +0.54, p=0.0006* | +0.60, p=0.0002* | +0.67, p=0.0003* | +0.58, p=0.0002* | +0.54, p=0.0010* |
| EBA | Gabor | +0.50, p=0.0003* | +0.43, p=0.0029 | +0.57, p=0.0026 | +0.42, p=0.0032 | +0.41, p=0.0163 |
| FBA | Untrained | +0.22, p=0.0381 | +0.36, p=0.0027 | +0.20, p=0.0805 | +0.10, p=0.2520 | +0.36, p=0.0117 |
| FBA | GistPC | +0.63, p=0.0001* | +0.46, p=0.0005* | +0.44, p=0.0099 | +0.38, p=0.0225 | +0.46, p=0.0046 |
| FBA | Gabor | +0.68, p=0.0001* | +0.48, p=0.0002* | +0.36, p=0.0503 | +0.26, p=0.0439 | +0.41, p=0.0306 |
| VWFA-1 | Untrained | -0.09, p=0.7104 | -0.03, p=0.5717 | +0.06, p=0.3759 | +0.19, p=0.1355 | -0.05, p=0.6248 |
| VWFA-1 | GistPC | +0.06, p=0.3412 | -0.09, p=0.7600 | +0.27, p=0.0554 | +0.19, p=0.1054 | +0.19, p=0.1077 |
| VWFA-1 | Gabor | +0.11, p=0.2845 | -0.01, p=0.5333 | +0.28, p=0.1104 | +0.29, p=0.0059 | +0.13, p=0.2228 |
| VWFA-2 | Untrained | -0.06, p=0.6556 | +0.35, p=0.0275 | +0.26, p=0.0174 | +0.09, p=0.2263 | +0.20, p=0.1655 |
| VWFA-2 | GistPC | -0.01, p=0.5346 | +0.17, p=0.1793 | +0.27, p=0.0097 | -0.04, p=0.6383 | +0.12, p=0.2652 |
| VWFA-2 | Gabor | +0.12, p=0.2225 | +0.26, p=0.1046 | +0.39, p=0.0083 | +0.50, p=0.0004* | +0.25, p=0.0900 |

RDM:

| ROI | Contrastive vs. | sub-01 | sub-03 | sub-05 | sub-06 | sub-07 |
|---|---|---|---|---|---|---|
| FFA-1 | Untrained | +0.21, p=0.0001* | +0.19, p=0.0127 | +0.28, p=0.0004* | +0.34, p=0.0001* | +0.23, p=0.0001* |
| FFA-1 | GistPC | +0.15, p=0.0010* | +0.23, p=0.0018 | +0.25, p=0.0004* | +0.34, p=0.0001* | +0.21, p=0.0014* |
| FFA-1 | Gabor | +0.24, p=0.0001* | +0.23, p=0.0018 | +0.26, p=0.0017 | +0.31, p=0.0019 | +0.24, p=0.0001* |
| FFA-1 | Face-trained model | +0.18, p=0.0001* | +0.23, p=0.0068 | +0.25, p=0.0008* | +0.29, p=0.0004* | +0.21, p=0.0002* |
| FFA-2 | Untrained | +0.22, p=0.0009* | +0.19, p=0.0009* | +0.34, p=0.0001* | +0.16, p=0.0198 | +0.28, p=0.0001* |
| FFA-2 | GistPC | +0.20, p=0.0010* | +0.14, p=0.0016* | +0.30, p=0.0001* | +0.14, p=0.0024 | +0.24, p=0.0001* |
| FFA-2 | Gabor | +0.25, p=0.0001* | +0.18, p=0.0001* | +0.33, p=0.0002* | +0.16, p=0.0090 | +0.31, p=0.0001* |
| FFA-2 | Face-trained model | +0.24, p=0.0006* | +0.16, p=0.0023 | +0.29, p=0.0002* | +0.15, p=0.0085 | +0.25, p=0.0001* |
| OFA | Untrained | +0.18, p=0.0031 | +0.23, p=0.0051 | +0.24, p=0.0039 | +0.25, p=0.0007* | +0.22, p=0.0005* |
| OFA | GistPC | +0.09, p=0.1023 | +0.24, p=0.0030 | +0.28, p=0.0003* | +0.21, p=0.0009* | +0.18, p=0.0054 |
| OFA | Gabor | +0.16, p=0.0438 | +0.21, p=0.0238 | +0.36, p=0.0001* | +0.23, p=0.0022 | +0.25, p=0.0002* |
| OFA | Face-trained model | +0.12, p=0.0242 | +0.22, p=0.0037 | +0.18, p=0.0244 | +0.22, p=0.0027 | +0.20, p=0.0083 |
| PPA | Untrained | +0.41, p=0.0001* | +0.31, p=0.0001* | +0.22, p=0.0001* | +0.43, p=0.0001* | +0.39, p=0.0002* |
| PPA | GistPC | +0.23, p=0.0010* | +0.16, p=0.0005* | +0.07, p=0.0933 | +0.26, p=0.0027 | +0.25, p=0.0001* |
| PPA | Gabor | +0.37, p=0.0001* | +0.32, p=0.0001* | +0.18, p=0.0009* | +0.45, p=0.0001* | +0.33, p=0.0002* |
| OPA | Untrained | +0.21, p=0.0053 | +0.28, p=0.0003* | +0.16, p=0.0051 | +0.26, p=0.0001* | +0.33, p=0.0001* |
| OPA | GistPC | +0.15, p=0.0191 | +0.17, p=0.0036 | +0.07, p=0.1166 | +0.12, p=0.0327 | +0.26, p=0.0002* |
| OPA | Gabor | +0.25, p=0.0001* | +0.28, p=0.0001* | +0.21, p=0.0002* | +0.25, p=0.0007* | +0.32, p=0.0002* |
| EBA | Untrained | +0.16, p=0.0392 | +0.09, p=0.1531 | +0.19, p=0.0187 | +0.21, p=0.0139 | +0.18, p=0.0094 |
| EBA | GistPC | +0.20, p=0.0016* | +0.13, p=0.0069 | +0.22, p=0.0002* | +0.23, p=0.0004* | +0.18, p=0.0009* |
| EBA | Gabor | +0.25, p=0.0007* | +0.21, p=0.0001* | +0.23, p=0.0025 | +0.27, p=0.0029 | +0.23, p=0.0006* |
| FBA | Untrained | +0.25, p=0.0013* | +0.20, p=0.0161 | +0.27, p=0.0002* | +0.14, p=0.0518 | +0.25, p=0.0001* |
| FBA | GistPC | +0.30, p=0.0001* | +0.21, p=0.0004* | +0.23, p=0.0001* | +0.14, p=0.0120 | +0.21, p=0.0001* |
| FBA | Gabor | +0.28, p=0.0001* | +0.27, p=0.0002* | +0.33, p=0.0001* | +0.17, p=0.0156 | +0.26, p=0.0001* |
| VWFA-1 | Untrained | +0.15, p=0.0019 | +0.12, p=0.0282 | +0.13, p=0.0726 | +0.06, p=0.0712 | +0.13, p=0.0221 |
| VWFA-1 | GistPC | +0.16, p=0.0002* | +0.06, p=0.0640 | +0.17, p=0.0043 | +0.05, p=0.1116 | +0.10, p=0.0292 |
| VWFA-1 | Gabor | +0.21, p=0.0022 | +0.15, p=0.0025 | +0.17, p=0.0135 | +0.07, p=0.1046 | +0.17, p=0.0021 |
| VWFA-2 | Untrained | +0.14, p=0.0078 | +0.09, p=0.0100 | +0.23, p=0.0081 | +0.06, p=0.1334 | +0.29, p=0.0003* |
| VWFA-2 | GistPC | +0.17, p=0.0005* | +0.05, p=0.0930 | +0.29, p=0.0002* | +0.07, p=0.0342 | +0.29, p=0.0004* |
| VWFA-2 | Gabor | +0.16, p=0.0051 | +0.06, p=0.1113 | +0.26, p=0.0017 | +0.02, p=0.3718 | +0.30, p=0.0001* |

**Paper-style Fig. 4 plots per method**

Same layout as Fig. 4 of the paper. Each bracket shows the number of subjects (out of 5) whose permutation test is significant.

![M1: tau split, univariate](outputs/figure_outputs/Figure4-Generalization-laion/tau/permutation-best-layers-veUnivar-paper-style.png)

![M1: tau split, RDM](outputs/figure_outputs/Figure4-Generalization-laion/tau/permutation-best-layers-veRSA-paper-style.png)

![M2: held-out clusters, univariate](outputs/figure_outputs/Figure4-Generalization-laion/clusters/permutation-best-layers-veUnivar-paper-style.png)

![M2: held-out clusters, RDM](outputs/figure_outputs/Figure4-Generalization-laion/clusters/permutation-best-layers-veRSA-paper-style.png)

![M3: OOD "unusual" images, univariate](outputs/figure_outputs/Figure4-Generalization-laion/ood-unusual/permutation-best-layers-veUnivar-paper-style.png)

![M3: OOD "unusual" images, RDM](outputs/figure_outputs/Figure4-Generalization-laion/ood-unusual/permutation-best-layers-veRSA-paper-style.png)

![Baseline: random 5-fold, univariate](outputs/figure_outputs/Figure4-Generalization-laion/random/permutation-best-layers-veUnivar-paper-style.png)

![Baseline: random 5-fold, RDM](outputs/figure_outputs/Figure4-Generalization-laion/random/permutation-best-layers-veRSA-paper-style.png)

**Contrastive advantage per condition**

- **What is plotted:** r(contrastive) − r(alternative) for each ROI and alternative model, under every condition (same colours as the best-layer plots in Section 4). Large markers are the mean ± SEM across subjects, and small dots are subjects.
- **Markers:** filled = significant group t-test (Bonferroni), open = not significant.
- **What it shows:**
  - The mean advantage is positive in every comparison and condition. The smallest is +0.015, for univariate VWFA-1 vs. untrained on the OOD images.
  - In most comparisons it is smaller than in the replication for every method, including the random baseline (median change −0.07). The held-out clusters show the largest drop (median −0.12).
  - On the OOD images it grows against the face-trained model and in PPA (vs. untrained and Gabor, univariate), and shrinks to near zero in VWFA-1.

![Contrastive advantage per condition, univariate](outputs/figure_outputs/Generalization-Comparison-laion/contrastive-advantage-veUnivar.png)

![Contrastive advantage per condition, RDM](outputs/figure_outputs/Generalization-Comparison-laion/contrastive-advantage-veRSA.png)

### S7. Note on the original statistics

On the authors' original NSD outputs, the published significance counts (31/33 univariate, 29/33 RDM vs. untrained/GistPC/Gabor) come out only with a Bonferroni correction over 58 tests. That count also includes the IPCL and supervised models (from `4-Encoding-Plots-Revision.ipynb`). The analysis notebook `4-Encoding-Plots.ipynb` corrects over 36 tests and gives 32/33 and 33/33. We report the original with 58 tests throughout so that it matches the paper.

### S8. Where to find everything

- **Scripts:** `revision/scripts/` 
  - `03`/`04`/`06`/`07`: Fig. 4 on LAION-fMRI
  - `08_encoding_permutation.py`: subject-level tests
  - `09_generalization.py`, `run_generalization.sh`: generalization
  - `compare_encoding.py`, `compare_generalization.py`: comparisons with the original
  - `save_figure4_stats.py`: statistics tables
  - `make_imagenet_ffcv.py`: rebuilds the ImageNet validation file (S2)
  - `02_lesioning.py`, `save_lesioning_results.py`, `compare_lesioning.py`: lesioning (Fig. 2) and the comparison with the authors' results
- **Tables:**
  - `outputs/figure_outputs/Figure4-Encoding-laion/encoding-best-layers-ttests.csv`
  - `outputs/figure_outputs/Figure4-Permutation-laion/permutation-tests-summary.csv`
  - `outputs/analysis_outputs/encoding_comparison-laion/`
  - `outputs/analysis_outputs/generalization_comparison-laion/`
  - `outputs/analysis_outputs/3f-Generalization-laion/`

---

## 8. AI usage

AI was used for
- converting notebooks into scripts, 
- building tables and plots with scripts that read the result files,
- documentation updating,
- and text rephrasing. 

All results come from code that we ran ourselves on the data, and we read and revised the outputs.
