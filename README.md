# HBCL

Hierarchy-based causal learning: node-level prediction, causal-behavior features,
learned hierarchy, and RHIP reconstruction with optional joint training.

This repository contains the authors' methods and main experimental workflows.
Private PNC data, pretrained checkpoints, experiment outputs and third-party
baseline implementations are not bundled.

## Layout

```text
README.md / requirements.txt / requirements-verified.txt
module.py       Base network, differentiable assignment and RHIP blocks
model.py        HBCL, differentiable hierarchy and RHIP assembly
trainNet.py     Public command dispatcher
utils.py        Data, losses, grouping and checkpoint helpers
examples/
  self_check.py Core forward/backward checks on small CPU tensors
  synthetic.py  Lorenz-96 data and directed ground-truth generation
  l96.py        Self-contained fixed-group HBCL example
src/
  features/     Causal-behavior export and NetSim/PNC feature construction
  hierarchy/    Clustering, differentiable learning and Power prior
  training/     Static/dynamic HBCL, RHIP joint training and NetSim variants
  analysis/     Classification, statistics, attribution, exports and plotting
  experiments/  NetSim and PNC hierarchy workflows
  configs/      Experiment and stage configurations
```

## Environment

Python 3.11 is used for local verification. Install dependencies in your environment:

```bash
python -m pip install -r requirements.txt
```

The versions used for verification on 2026-10-09 are recorded in
[`requirements-verified.txt`](requirements-verified.txt): Python 3.11.10,
NumPy 2.0.1, scikit-learn 1.5.2, PyTorch 2.4.0, PyYAML 6.0.2, SciPy 1.14.1,
pandas 3.0.5 and Matplotlib 3.9.2. The host was Windows 10 x64; PyTorch was
built with CUDA 12.1. The release regression and NetSim smoke checks used CPU.
For those direct package versions, use:

```bash
python -m pip install -r requirements-verified.txt
```

This records the existing verification environment; it is not a complete lock
of transitive dependencies or a record of a fresh installation.

Run commands from this repository root. Choose an output directory outside the
repository and supply your own data paths. CUDA is optional. Numerical parity
across different PyTorch, BLAS, GPU and scikit-learn versions is not guaranteed.
