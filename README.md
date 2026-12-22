# CL-MemoryLab

**Memory-Efficient Continual Learning: Mitigating Catastrophic Forgetting in Deep Neural Networks**

The project studies how classifiers retain older classes when only a small amount of learned information can persist. The dashboard opens on the **DINOv2 transfer study**. Select **cnn** in the sidebar for the original benchmark.

- [New research brief](transfer/Research-Brief.pdf) · [Experiment design and reproduction](transfer/README.md) · [Arabic guide to the upgrade](TRANSFER-AR.md)
- [Original CNN research report](research/report.pdf) · [Original walkthrough](research/walkthrough.mp4) · [Installation in Arabic](START-AR.md)

## Transfer study

A frozen DINOv2 ViT-S/14 encodes the images. Four classifiers learn without replay from 50 training examples per class. Across three draws and both datasets, 24 new runs test whether compressed statistics preserve accuracy. Results use 10,000 official test images for each dataset.

| Method | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Cosine prototypes | 79.06% | 60.61% |
| Ridge regression | **83.50%** | 62.61% |
| Regularized LDA | 83.44% | **65.05%** |
| LDA with 8-bit storage | 83.44% | 65.01% |

The compact LDA saves about three quarters of the classifier storage compared with FP32 LDA. The 0.5 MB cap covers persistent classifier statistics. Frozen encoder parameters take another 88.23 MB. The CNN experiment differs in pretraining, model size, training sample count and input resolution. See the [transfer study](transfer/README.md) for interpretation and limitations.

Use **Transfer study** to compare the four classifiers. **Classify an image** accepts test images and external photos. Enable **Compare this image across models** for predictions from the four heads and the prior CNN. If the small update omitted the encoder, first use retrieves it from [Meta AI](transfer/weights/README.md). The full package includes it.

## Original CNN experiments

The primary study contains 72 experiments and six resolution controls. The [resolution study](resolution_study/README.md) and [epoch study](epoch_study/) contain follow-ups. The earlier report and video describe the primary experiment. The remainder of this section describes that original setup.

Final test accuracy is averaged over three training seeds. The table shows the 0.5 MB setting. Each dataset uses its entire official training and test splits.

| Learner | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Sequential fine-tuning | 15.50% | 5.05% |
| Online EWC | 14.37% | 3.28% |
| Experience replay, 32 x 32 images | 22.96% | 5.79% |
| Task-boundary DER variant | 14.87% | 4.30% |
| Proposed mixed-resolution replay | 26.46% | 9.76% |
| Input-resolution replay control | **43.25%** | **13.38%** |
| Joint training with full historical access | 49.24% | 19.01% |

At 10 MB, raw replay reaches 43.37% and 13.20% respectively. The compact CNN sees antialiased 8 x 8 images. The additional 0.5 MB control stores exactly those inputs. The report discusses how this architectural choice changes the comparison. The per-budget means and sample standard deviations are in [the main summary](results/summary.csv) and [the control summary](ablation/results/summary.csv).

## Run locally

Tested with Python 3.12 on Linux, PyTorch 2.8.0 CPU and Torchvision 0.23.0. Use the repository root as the working directory. Allow space for both compressed archives and their approximately 370 MB of extracted files, in addition to Python and the libraries. The PDF, video and result tables can be opened offline without installing Python. Installing dependencies requires a package source. Training works offline with the bundled data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. On macOS, install Torch and Torchvision from PyPI using `requirements.txt` directly. For a CUDA installation, select the matching 2.8.0 wheel using the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) and pass `--device cuda`. The shipped results use CPU. Streamlit prints the local address, usually `http://localhost:8501`.

Select CIFAR-10 or CIFAR-100 and a budget in the sidebar. **Method comparison** shows mean and standard deviation. **Explore a run** selects a method, seed and stage, with an accuracy matrix, stability and plasticity curves, and class-labeled confusion counts. **Training monitor** reads scalar events from unfinished runs and refreshes the latest recorded stage. To view another run collection, point the environment variable `CL_RESULTS` at its results directory before starting Streamlit.

## Reproduce or audit

Re-evaluate a bundled checkpoint on all 10,000 official test images and compare its final integer confusion matrix against the saved cells.

```bash
python evaluate.py checkpoints/cifar10-cnn-proposed-s11-b0.5.pt --verify
python -m pytest -q
```

Train one matched run in a separate output directory, then audit it.

```bash
python train.py --config configs/cifar10.yaml --methods proposed --seeds 11 --budgets 0.5 --output repeat
python evaluate.py repeat/checkpoints/cifar10-cnn-proposed-s11-b0.5.pt --results repeat/results --verify
```

Recreate the entire grid and the diagnostic control. Commands are single lines so they also work in PowerShell.

```bash
python train.py --config configs/cifar10.yaml configs/cifar100.yaml --methods finetuning ewc replay der proposed joint --seeds 11 22 33 --budgets 0.5 2 10 --output repeat
python train.py --config configs/cifar10.yaml configs/cifar100.yaml --methods input_replay --seeds 11 22 33 --budgets 0.5 --output repeat/ablation
python summarize.py --results repeat/results
python summarize.py --results repeat/ablation/results
tensorboard --logdir repeat/experiments
```

Each run ID includes dataset, backbone, method, seed and byte cap. Use a distinct output directory when changing class order, epochs or hyperparameters. Writing to the same output directory with the same run ID replaces its checkpoint and result files. Tiny floating-point differences may occur on a different device or software stack. Wall-clock times vary even when predictions reproduce exactly.

For a native-resolution experiment, try `python train.py --model resnet18 --methods replay --budgets 2 --output repeat/resnet`. This model is implemented and shape-tested. The primary benchmark checkpoints use SmallCNN. Full FP32 online EWC requires two extra parameter-sized arrays and reports an error for infeasible budgets. For a standalone EWC run choose a budget at least as large as the stated requirement. A local notebook can explore the saved data in [notebooks/explore.ipynb](notebooks/explore.ipynb). Run it from this repository or its notebooks folder.

## Original experiment design

- CIFAR-10 introduces (cat, dog), (automobile, truck), (airplane, ship), (horse, deer), (bird, frog). CIFAR-100 uses ten consecutive fine-label IDs per task. The benchmark masks unseen classes and never supplies a task ID for an individual prediction.
- A fixed seed controls initialization, independent per-stage minibatch shuffles and stochastic memory choices. All runs use Adam, a batch size of 128, learning rate 0.003 and three epochs per stage. The class order is constant across the three seeds. Only the joint reference can train from the entire history.
- EWC estimates a diagonal empirical Fisher from 64 single-example gradients, with online accumulation and the most recent anchor. DER stores historical pre-update logits from the final epoch and matches their active coordinates. It uses class-balanced task-boundary admission. The proposed method combines replay labels, historical logit regression, feature-stratified 6 x 6 examples and low-margin 32 x 32 examples.
- A decimal MB is 1,000,000 bytes. Replay counts every packed group header, image byte, teacher coordinate and width byte. EWC counts its two persistent tensor payloads. The common network is reported separately. Current-task scratch, minibatches, framework overhead and benchmark data need additional working RAM. The joint reference has unrestricted data access. Its budget marker of zero denotes an unbudgeted reference.
- Fine-tuning, EWC and joint are each run once per seed/dataset because larger caps do not change their computation. The dashboard reuses these references. Class-balanced rounding may leave capacity unused. At the smallest CIFAR-100 cap the hybrid full-resolution quota reaches zero.
- For each stage we retain average accuracy, peak-to-current signed forgetting, backward transfer from acquisition, old-task accuracy, new-task accuracy, auxiliary bytes, training seconds, record count and integer confusion counts. Final summaries use sample standard deviation over seeds. Disk checkpoints store final classifier weights for inference. Reproducing intermediate stages and learner state uses training from the recorded configuration.

## File guide

| Path | Contents |
|---|---|
| `configs/`, `src/`, `train.py` | Task orders, datasets, models, memory, algorithms and training engine |
| `data/` | Official archives in the ZIP, provenance and integrity checks |
| `results/*.json` | Configuration, class labels, complete accuracy triangle and stage metrics |
| `results/*.npz` | One confusion count array per stage, keyed task1, task2, ... |
| `results/runs.csv`, `results/summary.csv` | One row per physical run and one per aggregated condition |
| `checkpoints/`, `experiments/` | Final PyTorch models and TensorBoard event streams |
| `ablation/` | Matching artifacts for the six input-resolution control runs |
| `app.py`, `dashboard/`, `notebooks/` | Interactive viewer and executable results analysis |
| `research/` | 12-page PDF, figures, video, captions, transcript, oral-defense guide and builders |
| `tests/`, `evaluate.py` | Storage, Fisher, losses, metrics, model, UI and checkpoint checks |

The full ZIP includes both official CIFAR archives and the pretrained DINOv2 weights. The update packages reuse the original data directory. A source-only checkout fetches missing data on first use. The project code uses the [MIT license](LICENSE). Data attribution is in [data/README.md](data/README.md). Meta's pretrained parameters are distributed under their [Apache 2.0 license](transfer/weights/LICENSE.txt).
