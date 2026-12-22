# Do compressed class statistics retain accuracy?

[One-page research brief](Research-Brief.pdf) · [Per-run results](results/runs.csv) · [Matched comparisons](results/summary.csv) · [Numerical audit](audit.csv)

The research question is whether a single classifier can learn disjoint groups of classes, retain earlier groups and keep the learned state under 500,000 bytes. This extension measures the effect of compressing class statistics at every transition. It uses no image replay. It retains the original benchmark as a separate experiment.

## Results

| Dataset | Method | Top-1 ± SD (%) | Old (%) | Latest (%) | Drop (pp) | State (bytes) |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | Cosine prototypes | 79.06 ± 0.78 | 79.54 | 77.12 | 4.58 | 15,360 |
| CIFAR-10 | Regularized LDA | 83.44 ± 0.38 | 83.47 | 83.32 | 3.47 | 311,040 |
| CIFAR-10 | LDA, 8-bit storage | 83.44 ± 0.40 | 83.42 | 83.50 | 3.53 | 78,952 |
| CIFAR-10 | Ridge regression | 83.50 ± 0.25 | 83.62 | 83.00 | 3.77 | 311,040 |
| CIFAR-100 | Cosine prototypes | 60.61 ± 0.26 | 60.75 | 59.40 | 11.22 | 153,600 |
| CIFAR-100 | Regularized LDA | 65.05 ± 0.65 | 65.06 | 64.93 | 11.10 | 449,280 |
| CIFAR-100 | LDA, 8-bit storage | 65.01 ± 0.68 | 65.02 | 64.97 | 11.14 | 113,872 |
| CIFAR-100 | Ridge regression | 62.61 ± 0.57 | 62.81 | 60.80 | 11.33 | 449,280 |

All cells summarize three draws. Final top-1 is the mean of equally sized test tasks at the final stage. This equals accuracy over the entire official test split. SD is the sample standard deviation over training draws, in percentage points. Old and latest refer to final accuracy on previous tasks and the last task. Drop is the mean of the earlier tasks' previous best accuracy minus their final accuracy, in percentage points. A negative value would indicate improvement over the previous peak.

The compact LDA saved **74.6%** of classifier storage on CIFAR-10 (311,040 to 78,952 bytes) and **74.7%** on CIFAR-100 (449,280 to 113,872 bytes). Paired changes in top-1 for seeds 11, 22 and 33 were −0.02, +0.03 and −0.01 points on CIFAR-10 and −0.08, +0.01 and −0.04 points on CIFAR-100. Their means are 0.00 and −0.037 points. These small differences do not establish statistical equivalence.

The 8-bit classifier retained 83.42% accuracy on earlier CIFAR-10 tasks and 65.02% on earlier CIFAR-100 tasks. The highest mean on CIFAR-10 was 83.50% for ridge regression. Regularized LDA reached 65.05% on CIFAR-100. Choosing a classifier by a single successful picture can be misleading. For example, CIFAR-10 test image 1 is a cat, which compact LDA with seed 11 identifies correctly. It mistakes image 4, an airplane, for a bird. Image numbers here follow the one-based dashboard.

## Protocol

- Each original CIFAR split has 50,000 training images and 10,000 test images. For each of seeds 11, 22 and 33, the learner gets a fresh random draw of 50 distinct training images per class. Draws can overlap. That gives 500 images per run on CIFAR-10 and 5,000 on CIFAR-100. No CIFAR test image is used to update the classifier. The same test split was used for earlier project experiments.
- Each method uses the same class order and the same draw within a seed. CIFAR-10 introduces five pairs and CIFAR-100 introduces ten groups of ten in the original order in `configs`. Each class arrives once. Every stage predicts among all classes introduced up to that point. The learner receives no task ID at inference. A single pass consumes each new group.
- DINOv2 ViT-S/14 was pretrained externally on LVD-142M. Its weights stay frozen. Each RGB image is resized to 112 × 112 with antialiased bicubic interpolation, clamped to [0,1] and normalized with ImageNet statistics. The 384-dimensional CLS vector is L2-normalized before the classifier. The procedure shares feature extraction across seeds and methods because the encoder is deterministic and label independent. No preprocessing statistics are fitted to the test set.
- The benchmark prepares a cache for efficiency. Each update receives a single block of new classes and the previous compact state. Test features are read only for evaluation. Cache storage, dataset files, framework overhead, temporary matrices and the fixed encoder are outside the 500,000-byte limit. The limit covers persistent learner tensor payloads. Stage seconds time state updates only. Shared extraction counts and times are in each JSON. Prediction includes the temporary linear solve.
- Hyperparameters were fixed for the three full-precision methods. The compact LDA extension was added after the initial CIFAR-10 results. All four settings are reported. This makes the extension exploratory. The three seeds measure sampling variation with a single task order. Test-set ranking is descriptive. Tiny differences do not establish superiority.

## Methods

Let D = 384, K be the number of learned classes and n = 50. All calculations use FP32 unless indicated. Each class contributes its mean of unit-normalized image features.

1. **Cosine prototypes** normalize the class means and use their dot product with a unit query. Persistent storage is 4KD bytes.
2. **Ridge regression** accumulates the upper triangle of the uncentered Gram matrix G = XᵀX. The class means times n supply the feature sums for the one-hot regression targets. With λ = max(trace(G)/D, 1e-8), the weight matrix is the solution of (G + λI)W = XᵀY.
3. **Regularized linear discriminant analysis (LDA)** uses the within-class scatter G after subtracting the relevant class mean. The regularized pooled covariance is (G + λI) / [K(n-1)] with the same trace rule. For each class c solve Σw_c = μ_c. Prediction maximizes xᵀw_c − μ_cᵀw_c/2 with equal priors. Both FP32 matrix-based methods use 4KD + 2D(D+1) bytes.
4. **8-bit LDA storage** keeps a signed byte per mean component and off-diagonal correlation. Each class uses a float scale equal to its largest absolute mean component with a small numerical floor. Each scatter diagonal is retained in FP32. Every stage restores the previous scatter, adds the new contribution and requantizes the correlations. Each normalized value is clipped to [-1,1], multiplied by 127 and rounded to the nearest integer. Inference reconstructs floating-point statistics for the same regularized LDA rule. Storage is KD + 4K + D(D-1)/2 + 4D bytes. Tensor sizes include every scale and diagonal. The frozen encoder itself remains FP32.

## Reproduction on CPU

From the repository root in the existing Python 3.12 environment, run the following. On Windows replace `python` with `.\.venv\Scripts\python.exe` if the environment is inactive.

```bash
python train_transfer.py --output repeat/transfer
python evaluate.py transfer/checkpoints/cifar10-dinov2_s14-dino_lda8-s11-b0.5.pt --verify --threads 2
python audit_transfer.py --output repeat/audit.csv
python -m pytest -q
```

The training command creates all 24 runs without changing the shipped results. To reproduce only one benchmark add `--datasets cifar10` or `--datasets cifar100`. The first run may take minutes on a CPU. Use an empty directory with `--cache` to regenerate the features. To evaluate the new checkpoints pass their paths in `repeat/transfer/checkpoints`. For an audit of those checkpoints use `--root repeat/transfer --weights transfer/weights`. The source for the brief is `research/transfer_brief.py` and uses ReportLab from `research/requirements.txt`.

The audit fits independent FP64 batch references to all sampled training classes at once, solely for a numerical check. It compares final predictions with the incremental FP32 classifiers. For the compact method the reference is the incremental FP32 LDA. The audit never feeds information back to training. Small numerical discrepancies are possible on another computer.

All 24 saved heads reproduced their final confusion matrices exactly using cached features. On 64 randomly sampled images rechecked per dataset, freshly encoded features matched the cache exactly on this CPU. All 180,000 decisions made by the FP32 methods agreed with the independent batch implementation (three classifiers × three seeds × two test sets of 10,000). This counts repeated decisions on the same images. The compact LDA agreed with FP32 LDA on 99.53% of CIFAR-10 and 98.92% of CIFAR-100 predictions. Agreement measures consistency between classifiers and is distinct from classification accuracy.

## Interpretation and limitations

The frozen encoder has 22,056,576 parameters (88.23 MB) and already learned visual representations before this study. Its pretraining data could not be independently checked for overlap with CIFAR. The earlier CNN runs learned from scratch with a different input resolution, training set size and architecture. The difference between the two experiments combines all of these factors. Comparisons among the four DINOv2 methods hold those factors fixed. The compact-vs-full LDA comparison is the closest test of storage precision. It only measures classifier statistics. It makes no claim of an equivalent reduction in whole-model memory.

The application assigns one of the known classes even to unrelated photographs. Scores are uncalibrated. Personal uploads may differ substantially from CIFAR. The work makes no claim that the methods are new or that the results transfer to other domains. A follow-up study should vary class order, benchmark deployment RAM and latency, and evaluate on an independently held-out collection.

## Sources

- Oquab et al. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). [Official parameters and license](weights/README.md).
- Hayes and Kanan. [Lifelong Machine Learning with Deep Streaming Linear Discriminant Analysis](https://arxiv.org/abs/1909.01520). This implementation uses class blocks, packed scatter and a fixed trace rule.
- Krizhevsky. [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html). Data provenance is in [the project data guide](../data/README.md).
