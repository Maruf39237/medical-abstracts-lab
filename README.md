# Medical Abstracts Lab

**An end-to-end NLP classification experiment comparing transformer architectures, training strategies and computational efficiency on medical abstracts.**

[![Live application](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B)](https://medical-abstracts-lab.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Models](https://img.shields.io/badge/Model%20variants-42-purple)
![Classes](https://img.shields.io/badge/Classes-5-blue)

**Live website:** [Launch Medical Abstracts Lab](https://medical-abstracts-lab.streamlit.app/)

**Source repository:** https://github.com/Maruf39237/medical-abstracts-lab

> Educational machine-learning experiment only. This application classifies medical abstracts into dataset categories; it is not a clinical diagnosis, screening or treatment system.

## Contents

- [Project overview](#project-overview)
- [Dataset and exploratory analysis](#dataset-and-exploratory-analysis)
- [Model architectures](#model-architectures)
- [Experimental design](#experimental-design)
- [Training methodology](#training-methodology)
- [Experimental results](#experimental-results)
- [Additional optimization experiment](#additional-optimization-experiment)
- [Evaluation and resource usage](#evaluation-and-resource-usage)
- [Application features](#application-features)
- [System architecture](#system-architecture)
- [Repository structure](#repository-structure)
- [Installation and local usage](#installation-and-local-usage)
- [Model access and deployment](#model-access-and-deployment)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Developer guide and maintenance](#developer-guide-and-maintenance)
- [Verification and troubleshooting](#verification-and-troubleshooting)
- [Limitations and future experiments](#limitations-and-future-experiments)
- [Acknowledgements and reuse](#acknowledgements-and-reuse)

## Project overview

Medical Abstracts Lab investigates how model size, biomedical pretraining, parameter-efficient fine-tuning, class imbalance handling, input length and training duration affect multiclass medical text classification. It brings the entire experimental workflow together: data exploration, model training, evaluation, artifact export, numerical verification, an interactive comparison dashboard and CPU-based deployment.

The objective is not simply to maximize accuracy. Smaller models may be preferable when memory, latency or storage are constrained, while larger domain-specific models may provide better classification performance. The application exposes these trade-offs rather than hiding them behind a single prediction endpoint.

| Component | Scope |
|---|---:|
| Medical abstracts | 14,438 |
| Target categories | 5 |
| Transformer architectures | 6 |
| Training configurations per architecture | 7 |
| Distinct trained variants | 42 |
| Official test examples per variant | 2,888 |
| Saved test predictions across variants | 121,296 |
| Per-class evaluation records | 210 |
| Mapped figures | 56 |
| Main experimental notebooks | 5 |
| Application pages | 7 |

### What this experiment delivers

- A reproducible experimental design with six model families and seven training recipes per family.
- A saved-results dashboard, rather than expensive retraining or full-test evaluation on every page visit.
- A CPU-only prediction pipeline supporting one model or a sequential comparison of all 42 variants.
- A separation between application code, dataset/evaluation resources and trained weights.
- An explicit record of unsuccessful or non-improving experiments, not only the winning recipe.

The public demo is the quickest way to explore the experiment. Local reproduction of the original predictions requires the corresponding trained artifacts; access to the source code alone is not access to the weights.

## Dataset and exploratory analysis

Dataset: [TimSchopf/medical_abstracts](https://huggingface.co/datasets/TimSchopf/medical_abstracts).

Each record contains a medical abstract (`medical_abstract`) and a single target (`condition_label`). The task is five-way single-label classification, not multilabel disease detection. Dataset label IDs 1–5 are mapped to classifier indices 0–4 in the same order.

| Dataset partition | Abstracts | Purpose |
|---|---:|---|
| Original training | 11,550 | Source for training and validation |
| Experimental training | 9,817 | Parameter optimization |
| Validation | 1,733 | Checkpoint selection and comparison |
| Official test | 2,888 | Held-out split as provided by dataset |
| Total original records | 14,438 | Original training plus official test |

Validation is created from the original training partition using stratified sampling (15%, random state 42). The official test split is retained for comparison. This is a fixed-split experiment, not a leakage-free or independent clinical evaluation.

| Dataset ID | Category | Original train | Official test | Total | Share |
|---:|---|---:|---:|---:|---:|
| 1 | Neoplasms | 2530 | 633 | 3163 | 21.91% |
| 2 | Digestive system diseases | 1195 | 299 | 1494 | 10.35% |
| 3 | Nervous system diseases | 1540 | 385 | 1925 | 13.33% |
| 4 | Cardiovascular diseases | 2441 | 610 | 3051 | 21.13% |
| 5 | General pathological conditions | 3844 | 961 | 4805 | 33.28% |

### Exploratory data analysis (EDA)

The EDA notebook examines dataset structure, label frequencies, class imbalance, missing values, normalized duplicate texts, conflicting labels, text lengths, vocabulary and word-frequency patterns. Class-specific visualizations and word clouds help illustrate the characteristics of the abstracts. The dashboard presents saved tables and 34 EDA figures; it does not rerun the full analysis whenever a visitor opens the page.

Original exported figures are retained at 600 DPI. The catalog preparation script creates deduplicated PNG web copies using a maximum bounding box of 3,600 × 3,600 pixels (without upscaling smaller images). This pixel limit is separate from the original export DPI. The original files are not resized in place or replaced by the web copies. The complete gallery contains 34 EDA, 7 baseline evaluation, 5 LoRA evaluation and 10 improvement experiment figures.

### Data quality and overlap

| Audit | Count |
|---|---:|
| Missing abstract values | 0 |
| Empty abstracts after whitespace normalization | 0 |
| Missing target labels | 0 |
| Repeated abstract rows beyond first occurrence | 3211 |
| Repeated abstract groups | 2929 |
| Abstract groups appearing in both train and test | 988 |
| Abstract groups with conflicting target labels | 2929 |

The post-validation split audit also identifies 532 shared normalized abstract groups between training and validation, 852 between training and test, and 171 between validation and test. These pairwise counts need not be disjoint. Repeated texts and inconsistent labels can distort model comparisons and limit interpretation of generalization. The original dataset was not deduplicated or relabeled for the main experiment. A future group-disjoint evaluation is needed.

## Model architectures

| Architecture | Starting checkpoint | Adaptation |
|---|---|---|
| BERT-Tiny | `prajjwal1/bert-tiny` | Full fine-tuning of a compact BERT |
| TinyBERT | `huawei-noah/TinyBERT_General_4L_312D` | Full fine-tuning of a distilled model |
| DistilBERT | `distilbert-base-uncased` | Full fine-tuning of a distilled BERT |
| MiniLM | `microsoft/MiniLM-L12-H384-uncased` | Full fine-tuning of an efficient transformer |
| MobileBERT | `google/mobilebert-uncased` | Full fine-tuning of a resource-oriented BERT |
| BioMedBERT-LoRA | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | Biomedical pretrained encoder with LoRA and classification head |

The first five models provide general-language baselines at different computational scales. BioMedBERT adds biomedical-domain pretraining and parameter-efficient adaptation. Because both pretraining domain and adaptation strategy differ, the comparison does not isolate the causal effect of LoRA alone.

### Parameter footprint

| Architecture | Total training-model parameters | Trainable parameters |
|---|---:|---:|
| BERT-Tiny | 4,386,565 | 4,386,565 |
| TinyBERT | 14,351,813 | 14,351,813 |
| DistilBERT | 66,957,317 | 66,957,317 |
| MiniLM | 33,361,925 | 33,361,925 |
| MobileBERT | 24,584,453 | 24,584,453 |
| BioMedBERT-LoRA | 111,259,402 | 1,773,317 |

The five standard baseline parameter counts were reconstructed from saved configurations and checked against the corresponding improvement runs, not recovered as historical GPU measurements. LoRA reduces the number of trainable parameters, not the need to load the backbone during inference. Parameter count is not the same as runtime RAM usage or serialized checkpoint size.

## Experimental design

Every architecture is evaluated with the following seven configurations. Internal IDs are preserved in the model catalog and checkpoint paths.

| Configuration | Internal ID | Loss / data strategy | Max tokens | Epoch budget: standard / LoRA |
|---|---|---|---:|---:|
| Baseline | `baseline` | Original weighted training | 256 | 3 / 6 |
| Square Root Weights | `01_sqrt_weights` | Moderated class weighting | 256 | 3 / 6 |
| Unweighted Cross-Entropy | `02_unweighted` | No class weights | 256 | 3 / 6 |
| Extended Context | `03_max_length` | Weighted loss, longer context | 512 | 3 / 6 |
| Extended Training | `04_more_epochs` | Weighted loss, more epochs | 256 | 5 / 8 |
| Random Oversampling | `05_oversampling` | Resampled training data, unweighted loss | 256 | 3 / 6 |
| Data Augmentation | `06_augmentation` | Training text variations, weighted loss | 256 | 3 / 6 |

Epoch budgets are configured maxima; early stopping is used for the LoRA training runs, with patience 2. The five standard architectures use their configured epoch budgets and best validation checkpoint selection, without the LoRA early-stopping callback. Baseline FP32 and FP16 BioMedBERT exports are precision representations of the same trained variant, not two independent experiments.

### Motivation for each experiment

1. **Baseline:** establish a reference for every architecture before modifying training settings.
2. **Square Root Weights:** reduce the aggressiveness of inverse-frequency weighting while still accounting for class imbalance.
3. **Unweighted Cross-Entropy:** test whether standard cross-entropy performs better than explicit class reweighting.
4. **Extended Context:** test whether preserving more of long abstracts improves classification, at the cost of greater attention computation.
5. **Extended Training:** investigate whether additional optimization steps improve performance or introduce overfitting.
6. **Random Oversampling:** increase minority-class representation through training-only resampling. Repeated examples may increase overfitting.
7. **Data Augmentation:** introduce controlled training text variations using a small dictionary of discourse-marker substitutions and spelling alternatives (for example, however/nevertheless and colour/color). One matched span is replaced per generated variant, preserving case where applicable. Duplicate generated texts are rejected case-insensitively. The target is up to 50% additional examples per class, not a guaranteed 50% increase. No external paraphrasing model is used.

### Training data changes

| Category | Original training | Oversampled | Augmented | Added by augmentation |
|---|---:|---:|---:|---:|
| Neoplasms | 2,150 | 3,267 | 3,006 | 856 |
| Digestive system diseases | 1,016 | 3,267 | 1,381 | 365 |
| Nervous system diseases | 1,309 | 3,267 | 1,682 | 373 |
| Cardiovascular diseases | 2,075 | 3,267 | 2,886 | 811 |
| General pathological conditions | 3,267 | 3,267 | 4,170 | 903 |
| **Total** | **9,817** | **16,335** | **13,125** | **3,308** |

Random oversampling draws training indices with replacement until every class reaches the largest training class count. Augmentation adds only the accepted variations. Both transformations operate after splitting, on the training subset only; validation and official test records remain unchanged. The already-existing overlap in the original data is a separate limitation.

Source: `Results/Improvement_Results/tables/training_sample_counts.csv` and the training-data preparation code in Notebook 04.

These are comparisons of training recipes on one fixed dataset split. They are not repeated-seed significance tests or a complete factorial hyperparameter search.

## Training methodology

Training is performed in Kaggle notebooks using PyTorch, Hugging Face Transformers, Datasets, PEFT and scikit-learn. The deployment application does not train models.

| Setting | Standard models | BioMedBERT-LoRA |
|---|---|---|
| Learning rate | 2e-5 | 1e-4 |
| Target effective batch size | 16 | 16 |
| Weight decay | 0.01 | 0.01 |
| Random state | 42 | 42 |
| Improvement-run warmup ratio | 0.10 | 0.10 |
| Early stopping patience | Not used | 2 |
| Learning-rate scheduler | Linear | Cosine |
| Maximum gradient norm | 1.0 | 1.0 |
| Best checkpoint metric | Validation Macro-F1 | Validation Macro-F1 |
| Maximum sequence length | 256 or 512 | 256 or 512 |

Physical batch sizes are adjusted for available memory, with gradient accumulation used to target the effective batch size. Tokenizers are checkpoint-specific; padding and truncation follow the training configuration. The validation Macro-F1 is used for model selection. The saved test metrics are calculated on the official test split.

### Loss and checkpoint selection

The balanced class weights are calculated from the original experimental training subset only:

```text
w(c) = N / (K × n(c))
```

Here `N` is the number of training examples, `K = 5`, and `n(c)` is the number of training examples in class `c`. The weighted recipe passes these weights to PyTorch cross-entropy. The square-root recipe uses `sqrt(w(c))`; the unweighted recipe passes no class weights. Random oversampling also uses unweighted cross-entropy. Augmentation retains the original training-subset weights. PyTorch's weighted mean reduction normalizes by the sum of the target weights in the batch.

Training evaluates and saves checkpoints by epoch, selects the best checkpoint using validation Macro-F1, and records training histories. The evaluation pipeline produces test predictions, aggregate scores, per-class reports and confusion matrices. GPU precision is chosen according to the notebook's runtime support; saved evaluation results are not assumed to be fresh CPU scores.

### Parameter-efficient fine-tuning

The BioMedBERT LoRA configuration uses rank 32, alpha 64, dropout 0.10, query/key/value attention projections, no LoRA bias and a saved classification head (`modules_to_save=["classifier"]`). LoRA adds trainable low-rank updates to pretrained weight matrices instead of updating every backbone parameter. The recovered parameter inventory records 111,259,402 total and 1,773,317 trainable parameters for the LoRA training configuration (approximately 1.59%). The merged baseline checkpoint and adapter-based improvement checkpoints have different storage/loading requirements.

## Experimental results

All percentages below come from the saved model catalog. Validation Macro-F1 is used to select the preferred variant for each architecture. Test results are descriptive; they should not be interpreted as independent confirmation on a duplicate-free dataset.

### Best validation-selected variant per architecture

| Architecture | Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|
| BERT-Tiny | Random Oversampling | 47.14% | 50.87% | 47.88% |
| TinyBERT | Random Oversampling | 49.35% | 53.57% | 50.30% |
| DistilBERT | Unweighted Cross-Entropy | 62.65% | 64.68% | 64.64% |
| MiniLM | Square Root Weights | 59.35% | 59.87% | 59.32% |
| MobileBERT | Square Root Weights | 62.93% | 62.88% | 63.28% |
| BioMedBERT-LoRA | Unweighted Cross-Entropy | 65.72% | 65.27% | 65.43% |

### Complete 42-variant results

#### BERT-Tiny

| Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Baseline | 41.34% | 43.77% | 41.08% |
| Square Root Weights | 41.64% | 48.23% | 41.12% |
| Unweighted Cross-Entropy | 34.04% | 49.20% | 34.48% |
| Extended Context (512) | 42.18% | 44.46% | 42.12% |
| Extended Training | 46.89% | 50.42% | 47.45% |
| Random Oversampling | 47.14% | 50.87% | 47.88% |
| Data Augmentation | 46.14% | 48.75% | 45.35% |

#### TinyBERT

| Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Baseline | 44.76% | 50.14% | 45.85% |
| Square Root Weights | 40.20% | 48.55% | 39.97% |
| Unweighted Cross-Entropy | 36.82% | 51.07% | 36.00% |
| Extended Context (512) | 41.53% | 46.88% | 40.46% |
| Extended Training | 49.08% | 53.43% | 49.73% |
| Random Oversampling | 49.35% | 53.57% | 50.30% |
| Data Augmentation | 48.40% | 52.60% | 48.76% |

#### DistilBERT

| Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Baseline | 61.58% | 62.60% | 62.45% |
| Square Root Weights | 62.43% | 64.23% | 64.25% |
| Unweighted Cross-Entropy | 62.65% | 64.68% | 64.64% |
| Extended Context (512) | 61.59% | 62.71% | 62.62% |
| Extended Training | 61.41% | 63.26% | 63.06% |
| Random Oversampling | 61.20% | 62.19% | 62.06% |
| Data Augmentation | 61.19% | 63.12% | 62.89% |

#### MiniLM

| Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Baseline | 54.46% | 57.65% | 56.04% |
| Square Root Weights | 59.35% | 59.87% | 59.32% |
| Unweighted Cross-Entropy | 40.11% | 55.02% | 38.80% |
| Extended Context (512) | 54.56% | 57.51% | 55.77% |
| Extended Training | 58.19% | 60.63% | 60.24% |
| Random Oversampling | 58.81% | 59.83% | 59.36% |
| Data Augmentation | 56.57% | 59.49% | 58.53% |

#### MobileBERT

| Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Baseline | 61.56% | 60.49% | 60.63% |
| Square Root Weights | 62.93% | 62.88% | 63.28% |
| Unweighted Cross-Entropy | 61.45% | 62.81% | 62.77% |
| Extended Context (512) | 61.80% | 61.43% | 61.45% |
| Extended Training | 62.76% | 62.22% | 62.40% |
| Random Oversampling | 62.43% | 62.47% | 62.41% |
| Data Augmentation | 61.47% | 60.80% | 60.56% |

#### BioMedBERT-LoRA

| Configuration | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---:|---:|---:|
| Baseline | 63.69% | 63.82% | 63.52% |
| Square Root Weights | 65.39% | 64.40% | 64.39% |
| Unweighted Cross-Entropy | 65.72% | 65.27% | 65.43% |
| Extended Context (512) | 63.97% | 64.02% | 63.83% |
| Extended Training | 63.35% | 64.27% | 63.98% |
| Random Oversampling | 63.13% | 64.06% | 63.88% |
| Data Augmentation | 63.65% | 63.89% | 63.52% |

### Interpretation

- BioMedBERT-LoRA with unweighted cross-entropy is the best validation-selected variant overall: 65.72% validation Macro-F1, 65.27% test accuracy and 65.43% test Macro-F1.
- Its test accuracy improves from 63.82% to 65.27% over the baseline (+1.45 percentage points); test Macro-F1 improves from 63.52% to 65.43% (+1.91 points).
- DistilBERT with unweighted cross-entropy provides a competitive general-language alternative (64.68% accuracy, 64.64% Macro-F1).
- Oversampling gives the best validation-selected results for BERT-Tiny and TinyBERT. Square-root weighting is preferred for MiniLM and MobileBERT.
- Extended context and additional epochs do not consistently improve every architecture. Accuracy alone can obscure weak minority-class performance, particularly for the smallest unweighted models.
- These differences describe observed outcomes, not statistically established superiority.

### BioMedBERT baseline export experiment: FP32 versus FP16

The original LoRA training run also compares its FP32 evaluation with the merged FP16 export. These are two representations of one training run, not additional members of the 42-variant grid.

| Saved evaluation | Test accuracy | Test Macro-F1 | Balanced accuracy | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| FP32 | 63.78% | 63.49% | 71.15% | 88.66% |
| FP16 | 63.82% | 63.52% | 71.18% | 88.66% |

The FP16 model/tokenizer export was recorded as 209.74 MiB. This comparison is an export/precision experiment, not INT8 quantization, and does not establish identical results for every input. The main catalog uses the saved FP16 baseline evaluation, while the deployed worker loads models for CPU inference in FP32.

## Additional optimization experiment

A separate follow-up notebook (Notebook 06, kept outside the main deployed experiment collection) investigates post-training optimization without retraining the six validation-selected models. It evaluates 20 configurations using original predictions, validation-tuned class bias, temperature scaling and soft-voting ensembles of the top 2, 3, 4 or 6 models, including bias-adjusted ensembles.

### All 20 follow-up configurations

Six individual models each have an original and a bias-adjusted result. Four ensemble sizes each have a soft-voting and a bias-adjusted result. Temperature scaling supports the probability combination; a positive scalar temperature by itself does not change an individual model's argmax. The table is ordered by validation Macro-F1, not test score.

| Model / ensemble | Rule | Validation Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|
| BioMedBERT-LoRA | Class bias | 66.20% | 64.85% | 65.10% |
| Top-2 ensemble | Class bias | 65.50% | 64.68% | 64.06% |
| BioMedBERT-LoRA | Original | 65.72% | 65.27% | 65.43% |
| Top-3 ensemble | Class bias | 65.28% | 65.37% | 65.25% |
| Top-4 ensemble | Class bias | 64.70% | 64.20% | 63.84% |
| Top-2 ensemble | Soft voting | 64.82% | 65.51% | 65.61% |
| Top-6 ensemble | Class bias | 64.31% | 63.75% | 63.72% |
| Top-3 ensemble | Soft voting | 63.93% | 65.17% | 65.19% |
| Top-4 ensemble | Soft voting | 63.76% | 64.61% | 64.64% |
| DistilBERT | Class bias | 63.40% | 64.44% | 64.05% |
| Top-6 ensemble | Soft voting | 63.43% | 64.27% | 64.13% |
| MobileBERT | Class bias | 63.22% | 62.53% | 62.81% |
| DistilBERT | Original | 62.65% | 64.68% | 64.64% |
| MobileBERT | Original | 62.93% | 62.88% | 63.28% |
| MiniLM | Class bias | 60.28% | 61.05% | 60.81% |
| MiniLM | Original | 59.35% | 59.87% | 59.32% |
| TinyBERT | Class bias | 56.90% | 56.82% | 55.74% |
| BERT-Tiny | Class bias | 56.76% | 55.37% | 55.23% |
| TinyBERT | Original | 49.35% | 53.57% | 50.30% |
| BERT-Tiny | Original | 47.14% | 50.87% | 47.88% |

The top-2 soft-voting result is the best observed test result in this follow-up, not the validation-selected winner. Its gain over the original best model is only 0.24 percentage points in accuracy and 0.18 points in Macro-F1. Bias adjustment helps some smaller models but does not improve the strongest validation-selected model on the official test set. No calibration-quality improvement is claimed solely from temperature scaling. The follow-up is retained as an experimental reference and is not integrated into the deployed 42-variant catalog. Its notebook and outputs are not part of the five-notebook repository layout described below.

### Non-overlap sensitivity analysis

Notebook 06 separately reports results on 1,878 official test records whose normalized text does not overlap the original training data, compared with all 2,888 official test examples. The highest observed accuracy in this restricted subset is 79.13% (top-3 bias-adjusted ensemble). This is a different evaluation population, not a 79.13% full-test result or proof of leakage-free training. No result from this subset replaces the main leaderboard. The follow-up verified reproduction of the six original test scores and the saved split signatures before evaluating its rules.

## Evaluation and resource usage

### Classification metrics

The dashboard exposes accuracy, macro/weighted/micro F1, precision and recall, balanced accuracy, one-vs-rest ROC-AUC, average precision, specificity, Matthews correlation coefficient, Cohen's kappa, log loss and confusion matrices where the saved source data supports them. Class-wise results include support, correct classifications, missed cases and false positives.

- Accuracy = correct predictions / total predictions.
- Precision = TP / (TP + FP); recall = TP / (TP + FN).
- F1 = 2 × precision × recall / (precision + recall).
- Macro-F1 gives every class equal weight; weighted F1 weights by class support.
- Balanced accuracy is the mean class recall for this multiclass task.
- Confusion matrices use actual classes as rows and predicted classes as columns.
- Log loss measures the quality of predicted probabilities, not merely the winning label.

### Additional metrics and interpretation

Specificity is TN / (TN + FP) for each one-vs-rest class. Macro specificity averages these class values. ROC-AUC summarizes ranking across thresholds; average precision summarizes the precision-recall relationship. Matthews correlation coefficient and Cohen's kappa provide complementary agreement measurements. In single-label multiclass classification, micro-F1 equals accuracy when all classes are included. These scores address different questions and should not be treated as interchangeable. Log loss requires probability scores and is derived only from available saved predictions.

### Computational measurements

Saved resources include training and validation sample counts, configured/completed epochs, batch sizes, gradient accumulation, parameter counts, trainable fractions, model file sizes, training duration and available GPU peak-memory and elapsed-session records. Historical elapsed time and peak GPU allocation are available for 36 of 42 variants; six are explicitly marked not recorded rather than estimated.

Local CPU inference uses FP32, including when a checkpoint was originally exported in FP16. Training/evaluation precision and live inference precision must therefore be distinguished. The interface reports model load time, inference latency, token counts and truncation. Timing depends on hardware, disk cache, download state and input length.

A Windows process-tree monitoring run with all 42 models sequentially observed a peak tree RSS of 1,061.9 MiB, peak worker RSS of 1,043.4 MiB, idle tree peak of 170.7 MiB and one simultaneous logical worker. These are local sampled measurements, not a guaranteed memory bound on Linux or Streamlit Cloud. The measurement excludes browser memory and can miss brief spikes. The monitoring implementation changed during optimization, so before/after differences cannot be attributed solely to reduced application memory.

### Website memory optimization experiment

Two local Windows monitoring runs exercised the 42-variant comparison:

| Observed measurement | Earlier run | Updated run |
|---|---:|---:|
| Peak combined process-tree RSS | 1,216.8 MiB | 1,061.9 MiB |
| Peak worker RSS | 1,045.0 MiB | 1,043.4 MiB |
| Peak idle tree RSS | 175.4 MiB | 170.7 MiB |

The updated peak tree measurement is 154.9 MiB lower (12.73%). However, process-tree grouping and Windows launcher accounting were also corrected, and OS working-set behavior can vary. This is an observed comparison, not a controlled causal estimate of savings. The updated measurement identifies one logical worker even when a Windows launcher has child processes. The optimization also delays the dataset import until Random Load is used and restricts CSV reads for log-loss calculations to required columns. No retraining, quantization, model-weight edits, or original EDA image changes were introduced by these runtime optimizations.

## Application features

| Page | Purpose |
|---|---|
| Home | Project summary, navigation and experiment highlights |
| Prediction | Custom text or random official test abstract; model selection and side-by-side prediction comparison |
| Dataset & EDA | Dataset composition, quality audits, text statistics and figure gallery |
| Experiments | Training recipes, individual histories, configuration details and experimental comparisons |
| Model Comparison | Leaderboard, saved evaluation metrics, confusion matrices and class-wise analysis |
| Resource Usage | Model sizes, parameters, training resources and available efficiency measurements |
| About | Methodology, limitations and non-clinical scope |

Prediction supports recommended variants ranked by validation Macro-F1, other metric-based selections, architecture tiers, class specialists and all variants. Each result displays the predicted category and five class scores. For a random official test example, the actual label can be revealed after successful prediction. Custom input does not have a known ground-truth label. Scores are model softmax outputs, not verified clinical confidence estimates.

### Prediction workflow

1. Enter a public or de-identified English medical abstract, or use Random Load to draw a labeled example from the official test split.
2. Select one or more variants, or choose all variants for the complete sequential comparison. Recommended variants are ranked by validation Macro-F1; they are not necessarily one per architecture.
3. Run prediction and inspect the winning class, five softmax scores, token information, and timing for each successful model.
4. For a loaded test example, reveal the actual dataset label and compare the predictions. Changing the input or selection invalidates stale prediction results; a text hash associates the label with the loaded example.

Random Load obtains the dataset and label metadata lazily and caches those dataset resources, not model objects. Manual input does not require the dataset download. The saved analysis pages do not require training checkpoints. The EDA gallery supports selecting multiple figures, displaying all figures in a section, and downloading web copies. Showing many images can increase browser memory and download-button data retained by Streamlit. The interface uses native Streamlit components and theme configuration with limited global metric-alignment CSS; it is not a custom HTML frontend.

## System architecture

```mermaid
flowchart TD
    A[Medical abstracts dataset] --> B[EDA and fixed split]
    B --> C[Five standard transformer baselines]
    B --> D[BioMedBERT LoRA baseline]
    C --> E[Six additional recipes per architecture]
    D --> E
    E --> F[Saved checkpoints and evaluation artifacts]
    C --> F
    D --> F
    F --> G[Export and catalog preparation]
    F --> H[Private Hugging Face model repository]
    G --> I[GitHub application and saved results]
    I --> J[Streamlit application]
    H --> K[CPU inference worker]
    J --> K
    K --> J
```

The application loads saved results for analysis pages and uses isolated subprocesses for prediction. Only one logical model worker runs at a time; the parent process does not retain all model weights in RAM. Local checkpoint files take priority, otherwise the worker downloads the required files from a pinned Hugging Face revision. The disk cache can accumulate multiple checkpoints even though the models are not retained simultaneously in memory.

Each worker loads its tokenizer and model, verifies label order or adapter compatibility, tokenizes the input, truncates to the configured length, runs `torch.inference_mode()`, applies softmax and returns structured JSON. The parent process monitors time and memory, cleans up worker processes and reports per-model errors. A lock prevents overlapping prediction batches within the application process. Input is limited to 16,000 characters and a batch to 42 variants.

The Linux memory guard uses cgroup v2 `memory.current - inactive_file` (clamped at zero) as an approximate working-set estimate, retaining a 64 MiB headroom check against `memory.max`. It also supports an optional configured RSS budget for sampled parent and worker processes. This avoids treating all inactive file cache as permanently occupied RAM, but cannot guarantee that the host will never terminate a process for memory exhaustion. `[RAM]` diagnostics show the limit, raw usage, inactive cache, estimated working set and headroom before workers and when the guard triggers. They are not a continuously logged peak-memory profile.

### Model lifetime and storage policy

- The Streamlit application process does not import the model runtime for prediction or retain model instances with `st.cache_resource`. Dataset resources may be cached independently.
- Each worker loads one model, returns its prediction, and exits. Handled timeouts and failures trigger process cleanup, including tracked descendants. Abrupt host termination cannot guarantee cleanup.
- The nonblocking lock is process-wide, not a distributed lock. Multi-process or multi-replica hosting needs an external queue or separate resource budgeting.
- Hugging Face model snapshots are stored in its persistent disk cache. The original README's temporary remote download policy no longer applies. The parent temporary working directory does not imply that the Hub cache is deleted after prediction.
- Remote downloads are restricted to the selected subfolder and relevant configuration, tokenizer and safetensors files, pinned to a 40-character commit SHA. The shared public BioMedBERT base can also be cached on disk. Its original revision is not assumed if it was not recorded.
- Disk cache and file-backed pages are different from simultaneously loaded model tensors. Do not remove a cache during an active prediction. Monitor both storage and host memory quotas.
- CPU inference uses FP32 with low-memory loading and no automatic INT8/ONNX conversion. A different precision or optimized backend would require separate evaluation.


## Repository structure

```text
medical-abstracts-lab/
├── .streamlit/config.toml
├── app.py
├── app_pages/
│   ├── home.py
│   ├── prediction.py
│   ├── eda.py
│   ├── experiments.py
│   ├── results.py
│   ├── leaderboard.py
│   ├── classwise.py
│   ├── resources.py
│   └── about.py
├── config/
│   ├── catalog.json
│   ├── remote_models.json
│   ├── remote_models.example.json
│   └── supplemental_*.json
├── kaggle/
│   ├── 01-eda.ipynb
│   ├── 02-pretrained-models-run.ipynb
│   ├── 03-biomedbert-lora-medical-abstracts.ipynb
│   ├── 04-medical-abstracts-performance-improvement.ipynb
│   └── 05-file04-export-only-audited.ipynb
├── Models/                  # Metadata; weights excluded from Git
├── Results/                 # Saved tables, metrics, figures and reports
├── scripts/
│   ├── __init__.py
│   ├── prepare_app.py
│   ├── recover_baseline_resources.py
│   ├── final_project_audit.py
│   ├── export_test_data.py
│   ├── measure_website_ram.py
│   ├── verify_models.py
│   ├── upload_models_hf.py
│   └── verify_hf_upload.py
├── static/                  # Web-ready figures and interface assets
├── tests/                   # Catalog, worker and saved-resource tests
├── utils/
│   ├── __init__.py
│   ├── common.py
│   ├── ui.py
│   ├── inference.py
│   ├── worker.py
│   ├── supplemental.py
│   └── supplemental_ui.py
├── requirements.txt
├── .gitignore
└── README.md
```

`config/catalog.json` connects model IDs to checkpoint paths, class labels, saved metrics and figures. `config/remote_models.json` provides remote checkpoint locations. `utils/common.py` validates paths and availability; `utils/worker.py` performs model inference; `utils/inference.py` orchestrates subprocesses; `utils/supplemental.py` and `utils/supplemental_ui.py` expose additional saved experimental information.

## Installation and local usage

### Prerequisites

- Git and Python 3.10 (local tested version: 3.10.11).
- Internet access for installing packages and downloading the dataset or remote checkpoints when needed.
- Sufficient disk space for Python dependencies and model cache. The uploaded model repository contains approximately 4.04 GiB of artifacts, excluding any additional downloaded base model or dependency cache.
- A GPU is not required for the Streamlit inference application. GPU access is recommended for retraining.

### 1. Clone the repository

```bash
git clone https://github.com/Maruf39237/medical-abstracts-lab.git
cd medical-abstracts-lab
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The tested dependency file pins Streamlit 1.52.0, PyTorch 2.6.0+cpu, Transformers 4.49.0, PEFT 0.14.0, Accelerate 1.15.0, Hugging Face Hub 0.36.2, Datasets 3.6.0, pandas 2.3.3, NumPy 2.2.6, Pillow 12.3.0, psutil 7.2.2 and safetensors 0.8.0. The CPU PyTorch index is included. The exact pins are intended for the tested environment; other operating systems or processor architectures may require a compatible PyTorch wheel and corresponding dependency adjustments. The application requirements are not a complete training environment specification.

Windows users who prefer not to activate a PowerShell environment can run commands directly through `.venv\Scripts\python.exe`. In VS Code or Jupyter, select the corresponding virtual-environment interpreter. The previously documented Python 3.11 setup has been superseded by the tested Python 3.10.11 environment. Do not assume the pinned Linux/Windows CPU wheel can be installed unchanged on macOS or ARM; verify available wheels and adjust the PyTorch installation if necessary.

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` or the URL printed by Streamlit. Saved analysis pages can be explored without downloading every model. Prediction requires accessible checkpoints; cloning the public source repository alone does not grant access to private weights.

### 5. Smoke-test existing local artifacts

Once the required local checkpoints and compatible base model are available, a specific variant can be checked without launching the website:

```bash
python -m scripts.verify_models --id "BioMedBERT-LoRA::01_sqrt_weights"
```

Check all variants sequentially:

```bash
python -m scripts.verify_models --all
```

The full check writes `Results/Reports/inference_smoke_test.csv`; selected-model checks use `Results/Reports/inference_smoke_test_selected.csv` so they do not overwrite the full report. These are single-abstract CPU smoke tests, not a new calculation of test accuracy. Do not run the full local artifact audit on a weights-free clone and expect all local checks to pass.

## Model access and deployment

### Using existing trained checkpoints

The trained artifacts are stored in the private Hugging Face repository `Maruf39237/medical-abstracts-lab-models`. The public GitHub repository intentionally excludes large weight files. The model mapping pins revision `c1c930dd5cadc656c90140f40124b166f4eaac3f`.

If you have been granted repository access, authenticate with a Hugging Face read token. In Windows PowerShell:

```powershell
$env:HF_TOKEN = "YOUR_AUTHORIZED_READ_TOKEN"
```

In Linux/macOS:

```bash
export HF_TOKEN="YOUR_AUTHORIZED_READ_TOKEN"
```

Alternatively, authenticate through the Hugging Face CLI. Never commit tokens or share them in logs. An arbitrary Hugging Face account or read token does not grant access to this private repository.

Without access, use the public live demo or retrain the models and place compatible checkpoints in the catalog's local paths. You can also configure your own authorized Hugging Face model repository using `config/remote_models.example.json` as a reference. Maintain the exact class order, model type, tokenizer and context length for each entry. Do not reuse the original evaluation metrics for newly trained weights unless they have been evaluated and exported again.

Standalone checkpoints require their configuration, tokenizer and safetensors weights. Adapter checkpoints require adapter configuration, adapter weights, tokenizer and a compatible BioMedBERT base model with the saved classification head. The base model can be downloaded separately or supplied via `BIOMEDBERT_BASE_DIR`. `BIOMEDBERT_BASE_REVISION` can pin the base revision when available.

### Maintaining a separate model repository

The existing remote mapping has a top-level `models` dictionary. Each key is a stable variant ID, with `repo_id`, `revision`, and `subfolder` fields. For example, the original mapping for one model is:

```json
{
  "models": {
    "BERT-Tiny::baseline": {
      "repo_id": "Maruf39237/medical-abstracts-lab-models",
      "revision": "c1c930dd5cadc656c90140f40124b166f4eaac3f",
      "subfolder": "Models/Medical_Abstracts_Classification/BERT-Tiny"
    }
  }
}
```

This is an illustrative one-entry excerpt, not a replacement for the complete 42-entry mapping. If you train and host your own checkpoints, change the repository, revision and path for every relevant variant. A token must have permission for the chosen repository. Set `BIOMEDBERT_BASE_DIR` only to a compatible trusted base directory; `BIOMEDBERT_BASE_REVISION` is optional and should be the actual matching revision if known.

For maintainers with all local artifacts, the uploader is a dry run by default:

```bash
python -m scripts.upload_models_hf
```

After checking licenses, authorization, and the dry-run output, a maintainer can explicitly upload to their own private repository:

```bash
python -m scripts.upload_models_hf --upload --repo YOUR_ACCOUNT/YOUR_PRIVATE_MODEL_REPO
```

This requires write access. A read token is sufficient for inference, not for uploading. Use the returned revision to configure your mapping. The original verification utility contains the original project's repository and revision constants; update those for your own repository before using it for hash verification.

### Streamlit Community Cloud

1. Fork or clone the application repository and push it to your GitHub account.
2. Create an app at [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select the repository, branch `main`, entry point `app.py` and a compatible Python version.
4. For an authorized private model repository, enter the following in the app's Secrets settings:

   ```toml
   HF_TOKEN = "YOUR_AUTHORIZED_READ_TOKEN"
   ```

5. Deploy, open the app, and test a small model before testing BioMedBERT and the complete 42-variant sequence.

The public deployment uses GitHub for source code and saved resources, Hugging Face for model artifacts and Streamlit for the web application. The private model repository was verified against 265 local uploaded files totaling 4,332,615,593 bytes, including 42 catalog variants and one archived original adapter. All 265 sizes and hashes matched (43 LFS SHA-256 and 222 Git blob SHA-1 comparisons). The original repository verification is a metadata/hash check, not a fresh download and inference test. The latest cloud memory fix has passed the local full audit and the small-model cloud test. Complete cloud inference across all variants has not yet been established by the available verification record.

### Runtime configuration

| Environment variable | Purpose |
|---|---|
| `HF_TOKEN` | Authorized access to private model files |
| `HF_HOME` | Optional Hugging Face cache location |
| `HF_HUB_OFFLINE` | Offline operation when required artifacts are cached |
| `BIOMEDBERT_BASE_DIR` | Local compatible BioMedBERT base model |
| `BIOMEDBERT_BASE_REVISION` | Optional base model revision |
| `APP_CPU_THREADS` | Worker CPU thread count (default 2, bounded 1–4) |
| `APP_PREDICT_TIMEOUT_SECONDS` | Per-worker timeout (default 600 seconds) |
| `APP_MAX_TOTAL_RSS_MB` | Optional process RSS guard threshold; 0 disables this optional threshold, not the cgroup guard |

## Reproducing the experiments

The notebooks are intended to be run in order. Review their imports, package setup, output directories and GPU configuration before execution. Enable Kaggle internet access for downloading public datasets and starting checkpoints, or attach equivalent authorized local inputs. Preserve the seed, label mapping and split if comparing with the original saved results.

| Notebook | Role | Expected outputs |
|---|---|---|
| `01-eda.ipynb` | Dataset inspection and exploratory analysis | Distribution, text statistics, quality tables, EDA figures |
| `02-pretrained-models-run.ipynb` | Five general-language baselines | Checkpoints, training histories, test predictions, evaluation tables and figures |
| `03-biomedbert-lora-medical-abstracts.ipynb` | Biomedical LoRA baseline | Adapter/merged exports, precision comparison and evaluation artifacts |
| `04-medical-abstracts-performance-improvement.ipynb` | Six additional recipes for each of six architectures | 36 additional trained variants, experiment summaries, predictions and figures |
| `05-file04-export-only-audited.ipynb` | Export and audit existing Notebook 04 outputs | Audited portable artifacts without another training run |

The saved executed Notebook 01 copy is incomplete as JSON. Its exported EDA resources remain available and have passed file/catalog checks. A fresh run requires a valid source copy or reconstruction from the original Kaggle notebook; do not assume the incomplete repository copy can be executed. The historical Notebook 05 audit is not evidence of a new export run.

After training, preserve the original artifacts, organize them into the expected `Models/` and `Results/` paths and regenerate the catalog. The catalog builder expects the established export schema; arbitrary new checkpoint folders are not automatically equivalent to the original experiments.

```bash
python -m scripts.prepare_app
```

Run the baseline resource recovery script only when the corresponding original logs and metadata are present:

```bash
python -m scripts.recover_baseline_resources
```

For additional script options, inspect the source or use `--help` where supported. The upload utility is intended for maintainers with access to the configured remote repository; do not upload to the original owner's repository without permission.

## Developer guide and maintenance

### Key source modules

| File | Responsibility |
|---|---|
| `app.py` | Streamlit entry point, environment flags, navigation, sidebar and shared styling |
| `.streamlit/config.toml` | Native dark theme, static serving and server settings |
| `utils/common.py` | Repository-relative paths, catalog, remote mapping and artifact availability |
| `utils/ui.py` | Shared display names, metric cards, tables, model selectors and ranking |
| `utils/worker.py` | One-model CPU execution, local/remote resolution, adapter checks, tokenization and scores |
| `utils/inference.py` | Sequential process scheduling, locking, timeout, RAM diagnostics and cleanup |
| `utils/supplemental.py` | Supplementary metrics, training histories, resource data and quality tables |
| `utils/supplemental_ui.py` | Shared presentation of saved experimental information |
| `app_pages/prediction.py` | Input, selection, random test examples, prediction state and label reveal |
| `app_pages/results.py` | Model comparison page composition using leaderboard and class-wise modules |

### Maintenance commands

Run these commands from the repository root, using the installed virtual environment. Scripts are organized under `scripts/`; old root-level commands in the initial README no longer represent the current layout.

| Command | Purpose and prerequisites |
|---|---|
| `python -m scripts.prepare_app` | Rebuild catalog and web copies from organized saved resources; use a complete local export |
| `python -m scripts.recover_baseline_resources` | Recover available original baseline training information from local logs/metadata |
| `python -m scripts.export_test_data` | Export dataset test resources; requires dataset access and review of redistribution rights |
| `python -m scripts.verify_models --all` | Sequential local model smoke checks |
| `python -m scripts.final_project_audit --ui` | Saved resources, code wiring and default-state UI checks |
| `python -m scripts.final_project_audit --ui --inference` | Also perform fresh offline model smoke checks; requires local artifacts |
| `python -m scripts.measure_website_ram --budget-gb 2.7` | Launch and sample website process-tree memory |
| `python -m scripts.upload_models_hf` | Dry-run validation of the model artifact upload plan |
| `python -m scripts.verify_hf_upload` | Read-only size and hash checks against the configured original private revision |

The catalog builder retains an optional `--samples` flag from the initial application version. It can embed 15 public test examples in the catalog if redistribution is permitted, but the current Random Load functionality retrieves the official test data lazily instead. The saved catalog has no embedded sample examples. For routine use, leave the flag off.

### Adapting the experiment to a different dataset or new model

The current application is intentionally tied to five classes and a 6 × 7 experiment contract. To extend it, make coordinated changes rather than replacing a checkpoint folder while retaining the old metadata:

1. Define the new dataset schema, class-ID mapping, split policy and data quality checks. Keep validation tuning separate from test evaluation.
2. Update notebook model lists, label metadata, tokenizer/max-length configuration and training recipes. Retrain and evaluate the new models.
3. Export training histories, test predictions, per-class metrics, confusion matrices, model configurations, tokenizer files and safe model weights.
4. Update the catalog preparation code, model inventory, supplementary resource readers, `ARCHITECTURES`, remote mapping, class displays and all fixed-count audit assumptions that no longer apply.
5. Regenerate saved results and web figures, rerun tests and numerical consistency checks, and measure resource usage with the new model. Do not label previous metrics as results of the new model.
6. For another hosted deployment, upload only authorized model artifacts to a repository you control, pin the revisions and configure hosting secrets. Test the smallest model first, then the heaviest and finally a full sequential batch.

For an additional experiment using the same five classes, keep stable IDs, record the original training settings, and compare with the baseline on the same split. A group-disjoint split should be reported as a new evaluation protocol rather than mixed into the original leaderboard.

### Git and deployment hygiene

The public Git repository retains application source, notebooks, saved evaluation resources and model metadata. Large trained weights (`*.safetensors`, `*.bin`, etc.), virtual environments, secrets, caches, backup archives and selected local monitoring files are excluded. Do not ignore all of `Models/` or `Results/`: baseline metrics and other website resources are read from these directories. The `static/` gallery and catalog must be available before deployment; avoid rebuilding them unnecessarily on a resource-limited host.

```bash
git status --short
git diff --stat
```

Review the changed files before staging, and never commit a token or patient-identifiable information. `.gitignore` does not remove already tracked files or secrets from history. Check file sizes and third-party redistribution permissions before publishing. Do not commit the original bulk ZIP archives or local `.venv`. On a fork, use your own remote and authentication. The Streamlit service runs `app.py` and consumes the generated assets; it does not train the 42 models at startup.

## Verification and troubleshooting

Run the unit tests and full project audit from the repository root:

```bash
python -m unittest discover -s tests -v
python -m scripts.final_project_audit --ui
```

With all required local model artifacts and the base model available, run fresh offline inference checks:

```bash
python -m scripts.final_project_audit --ui --inference
```

The latest local full audit (2026-12-03) reported **99 PASS, 0 FAIL, 1 WARN, 0 SKIP**. It checked 42 local artifacts and fresh sequential predictions, 630 saved-result consistency comparisons, 56 mapped figures, six unit tests and automated default-state page execution. The single audit warning is the incomplete Notebook 01 JSON. The fresh inference check uses one fixed abstract, not a new evaluation of all 2,888 test records. Automated default-state tests do not verify every browser interaction or pixel-level image equivalence.

To monitor website memory while exercising predictions:

```bash
python -m scripts.measure_website_ram --budget-gb 2.7
```

Open the URL printed by the monitor, perform predictions and stop the monitor with Ctrl+C. Measurements are written to `Results/Reports/website_ram_measurements.csv`.

| Problem | What to check |
|---|---|
| Hugging Face 401 / repository not found | Token validity, repository permission, pinned revision and configured subfolder |
| Missing local model files | Download authorized artifacts or regenerate compatible checkpoints; metadata alone is insufficient |
| Memory limit warning | Inspect `[RAM]` diagnostics, actual cgroup limit, working set and host resources; test one model first |
| Slow first prediction | Initial checkpoint/base-model download and loading may dominate latency |
| Predict button remains disabled | Commit text input with Ctrl+Enter or focus change and select at least one model |
| Dependency conflicts | Use the tested Python version and a fresh environment; run `pip check` |
| Pillow large-image warning | Original high-resolution EDA images can exceed the warning threshold; use the web-ready copies for display and do not globally disable image safety checks |
| Notebook 01 JSON parsing error | Obtain the valid original source notebook; exported EDA resources are separately preserved |

## Limitations and future experiments

- Dataset duplicates, conflicting labels and split overlap limit the interpretation of generalization. A normalized-text group-disjoint split and label-quality audit are priorities for future experiments.
- Five broad dataset categories do not cover all diseases or represent patient-level diagnoses. The system is not validated for clinical reports, patient records or clinical decision-making.
- The experiment uses one fixed split and does not establish repeated-seed variability, statistical significance or external dataset generalization.
- Softmax scores are not calibrated medical probabilities. Future experiments could evaluate calibration error, reliability diagrams and abstention thresholds.
- Longer abstracts may be truncated; context-window experiments only compare the configured 256- and 512-token recipes.
- Some historical resource measurements were not recorded; local RSS and latency are hardware-dependent and cannot guarantee cloud resource availability.
- Future comparisons could include deduplicated evaluation, repeated seeds, focal loss, additional domain-specific checkpoints, controlled augmentation, longer-context models and separately validated quantization or distillation. These are proposed experiments, not completed results.
- Do not enter identifiable patient information into the public demonstration. Use public or appropriately de-identified abstracts.

### Verification scope and documentation sources

This README combines the original application setup document with the expanded experimental documentation. The numerical tables are based on the saved model catalog, EDA tables, training sample counts, saved notebook configurations, and Notebook 06's recorded output. The runtime instructions reflect the later source updates and project audit, not the initial application archive's older defaults. The live URL is the project's supplied deployment address. The latest reported small-model cloud test succeeded after the memory guard update; the available record does not establish a fresh all-42 cloud inference pass. No new training, full-test evaluation, remote upload, or live hosting verification is implied by this documentation update.

## Acknowledgements and reuse

This project uses the public [Medical Abstracts dataset](https://huggingface.co/datasets/TimSchopf/medical_abstracts), pretrained checkpoints listed above, [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Datasets](https://github.com/huggingface/datasets), [scikit-learn](https://scikit-learn.org/), [Streamlit](https://streamlit.io/) and [Kaggle](https://www.kaggle.com/).

Project repository: [Maruf39237/medical-abstracts-lab](https://github.com/Maruf39237/medical-abstracts-lab).

The public source repository and live demo are provided for exploring the experiment. Public visibility does not itself establish an open-source license or permission to redistribute third-party abstracts or checkpoints. Check the applicable dataset, model and dependency licenses and obtain any necessary permission before redistribution, commercial use or modification. The original project code and documentation are licensed under the MIT License (see LICENSE). Third-party datasets, pretrained models and other third-party materials remain subject to their respective licenses. Private model access remains subject to the repository owner's authorization.
