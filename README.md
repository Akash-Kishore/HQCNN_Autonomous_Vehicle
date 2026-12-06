# HQCNN Traffic Sign Classification

A research-oriented computer vision project exploring compact feature transformations for traffic-sign recognition using the German Traffic Sign Recognition Benchmark (GTSRB). Its motivation is to investigate whether quantum-inspired or quantum-circuit heads can offer useful alternatives to conventional classifiers, while comparing them with classical baselines.

## What is implemented in this repository

- ResNet18 image feature extraction and a 43-class traffic-sign classifier.
- A compact eight-dimensional bridge and a trainable trigonometric layer.
- A residual version combining a classical prediction path with the compact branch.
- Notebooks for preprocessing, model training, comparisons, robustness experiments and live crop classification.

**Important distinction:** the archived class named QuantumLayer implements a classical sine identity in PyTorch. It is not a quantum circuit or an execution on a quantum processor. Later research work separately evaluated a simulated variational quantum circuit against classical controls; those later results and code are not represented by this historical checkout.

## Contents

- [src/](src/): data loaders and classifier models.
- [notebooks/](notebooks/): experiments, architecture exploration and training notebooks.
- [results/](results/): historical saved evaluation output.
- [output.png](output.png): archived visual output.

## Use and limitations

Use a Python environment with PyTorch, torchvision and Jupyter. Obtain GTSRB separately and adapt notebook paths. Review the data splits and checkpoints before interpreting historical metrics. The repository concerns traffic-sign image classification, not a complete autonomous-driving system or verified vehicle control. No quantum advantage is established.
