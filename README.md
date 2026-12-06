# HQCNN Traffic Sign Classification

A research-oriented computer vision project exploring compact feature transformations for traffic-sign recognition using the German Traffic Sign Recognition Benchmark (GTSRB). Its motivation is to investigate whether quantum-inspired or quantum-circuit heads can offer useful alternatives to conventional classifiers, while comparing them with classical baselines.

## What is implemented in this repository

- ResNet18 image feature extraction and a 43-class traffic-sign classifier.
- A compact eight-dimensional bridge and a trainable trigonometric layer.
- A residual version combining a classical prediction path with the compact branch.
- Notebooks for preprocessing, model training, comparisons, robustness experiments and live crop classification.

The shipped QuantumLayer uses classical trigonometric operations in PyTorch. The PennyLane [environment notebook](notebooks/test_environment.ipynb) references src.quantum_circuit, which is absent from this tree, so that path is incomplete.

## Contents

- [src/](src/): data loaders and classifier models.
- [notebooks/](notebooks/): experiments, architecture exploration and training notebooks.
- [results/](results/): historical saved evaluation output.
- [output.png](output.png): archived visual output.

## Use and limitations

Use a Python environment with PyTorch, torchvision and Jupyter. Obtain GTSRB separately and adapt notebook paths. Review the data splits and checkpoints before interpreting historical metrics. The repository concerns traffic-sign image classification, not a complete autonomous-driving system or verified vehicle control. No quantum advantage is established.

## Data, models, and experiments

The [GTSRB benchmark](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) by Stallkamp and colleagues supplies the traffic-sign images and labels expected by the loaders. The precise redistributed CSV/image layout used locally is unspecified. Both shipped model modules initialize [TorchVision ResNet18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18) with pretrained ImageNet weights. [Run_Experiment.ipynb](notebooks/Run_Experiment.ipynb) trains the residual model and defines experiments with image corruptions. It also mentions a local CTSD data location without a pinned distribution. The [live demo notebook](notebooks/live_testing.ipynb) loads the [saved checkpoint](notebooks/hqcnn_unfrozen_best.pth) and expects an external camera feed. The tracked weight files are serialized PyTorch artifacts. Its recorded outputs are examples. Verify the cohort, checkpoint, and corruption settings before using the saved results.

## Run the notebooks

Use `jupyter lab` and open the experiment notebooks with their working directory set to notebooks/. Configure the data path and select CPU or CUDA as appropriate. NumPy, pandas and Pillow support loading, while scikit-learn, Matplotlib, seaborn and tqdm support experiments and reporting. OpenCV supports the live prototype, and PennyLane, Graphviz and torchviz appear in exploratory notebooks. There is no package manifest or lockfile pinning versions. The environment notebook is a smoke experiment, and no standalone test suite is provided. Commands and notebooks were untested during this review.
