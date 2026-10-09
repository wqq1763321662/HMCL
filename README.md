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

## Quick check

```bash
python -m examples.self_check
```

This uses small random tensors on CPU and writes no result files. It checks
HBCL prediction/graph shapes and gradients, backpropagation from the HBCL loss
to differentiable assignment logits, and RHIP cached-state and joint-feedback
forward/backward paths. Success ends with `All core checks passed`.
Run normally, without Python's `-O` option, so the assertions remain active.

Inspect any stage's arguments with `python trainNet.py STAGE --help`, for example
`python trainNet.py rhip --help`. Paths below beginning with `/path/` are
placeholders to replace with your own paths; quote paths containing spaces.

## Lorenz-96 example

```bash
python -m examples.l96 --output-dir ../l96_example
```

For a brief training/export/plotting check, run
`python -m examples.l96 --nodes 16 --regions 4 --length 100 --epochs 2 --device cpu --output-dir ../l96_quick`.
The full example uses 502 epochs. Use a fresh output directory for each run.
Outputs include `HBCL.pt`, `config.json`, `summary.json`, `results.npz` and
`graphs.png`; `summary.json` reports the selected epoch and graph metrics.

The example generates N=128, T=500, F=40 data and trains HBCL with fixed contiguous
node groups (K=32). The group count is exposed through `--regions`; other options are
`--nodes`, `--length`, `--seed`, `--epochs` and `--device`.

`make_contiguous_assignment(N, K, device=...)` in `utils.py` reproduces the original
weak-prior grouping: the first K-1 groups have floor(N/K) nodes and the last gets
the remainder. S is fixed, not optimized. This example bypasses feature-based
hierarchy discovery.

The release example uses a contiguous 70/15/15 split, training-only normalization
and minimum validation loss for checkpoint selection. It is an executable example,
not an assertion that it reproduces the historical manuscript table protocol.
A five-seed comparison (15/25/35/45/55) over K=4/8/16/32/64 selected K=32
by mean validation loss. Its mean heldout AUROC was 0.86894. K=8 had the highest
post-hoc AUROC (0.90785), but was not selected by the validation criterion; K=32
should not be interpreted as the best graph-recovery configuration.
The original generator's integration grid, burn-in and noise are retained. Graph
truth is used only after checkpoint selection. Results include an off-diagonal
AUROC/AP summary, checkpoint, arrays and a graph comparison. Generator truth uses
`truth[target, source]`; the example transposes matrices only for the displayed axes.

## NetSim full workflow

```bash
python trainNet.py netsim --data /path/to/sim4.mat --output-dir ../netsim_run --device cuda
```

This runs full-node training, causal feature export, fixed/reference/random and
learned assignments, downstream HBCL, and cached-state RHIP. The original NetSim
protocol uses 50 nodes and 7000/1500/1500 time-point splits. Concatenated simulation
boundaries are retained. Reference labels are a labelled control, not an
unsupervised result. Cached-state RHIP has a frozen backbone; joint feedback is
available through the separate RHIP stage.

For a short connectivity check, append `--profile smoke --seeds 15`. Smoke results
are not scientific benchmark results. `--methods` selects the hierarchy methods.
For the calibrated differentiable ablation, use `--methods differentiable` and
`--assignment-variant no_affinity|no_balance|no_entropy|plus_block|plus_feature`
with a separate output directory. `src/configs/netsim/reproduction.json` holds the
formal workflow parameters. Other assignment YAML files configure the generic
FeaturePackage trainer, which uses a different checkpoint selection protocol.

## PNC hierarchy and Power prior

The reported PNC graph-profile workflow accepts paired raw and row-normalized
`[time,node,node]` arrays. It fits features on the first 80% of each supplied
sequence and uses heldout projection fidelity for scale selection:

```bash
python trainNet.py pnc-hierarchy --raw /path/rest1_raw.npy /path/rest4_raw.npy --row /path/rest1_row.npy /path/rest4_row.npy --output-dir ../pnc_hierarchy
```

The configuration `src/configs/pnc/hierarchy.yaml` specifies K values, seeds and
methods. Selection combines projection fidelity, seed ARI, exp(-size CV) and a
parsimony penalty. It does not use anatomical reference labels. Its feature NPZ
can also feed the Power-prior stage:

```bash
python trainNet.py power --features ../pnc_hierarchy/features.npz --labels /path/power_labels.npy --output-dir ../power_hierarchy
```

`src/configs/pnc/power_prior.yaml` is independent of contiguous fixed grouping.
It initializes logits from zero-based Power labels `[N]`, uses a decaying
cross-entropy weight `0.1 * max(0, 1 - epoch/40)`, and exports the prespecified
epoch-40 assignment. This matches the stored 40-epoch variant; longer refinement
can be configured explicitly. Labels used here are training priors, so agreement
with them measures prior retention rather than independent ground-truth recovery.

## Training and export interfaces

For static causal training, copy an existing config such as
`src/configs/netsim/causal_netsim.yaml` and set `data.timeseries`,
`data.assignment`, `model.num_nodes`, `model.num_regions` and `device` for
your data. Data paths are resolved relative to `--data-root`; set `device: cpu`
in the copied YAML to use CPU. Supply a float32 time-series NPY `[T,N,F]` and
assignment NPY `[N,K]`. Fixed weak-prior assignments can be created with
`make_contiguous_assignment(N, K).numpy()` and saved with `numpy.save`.

```bash
python trainNet.py causal --config /path/config.yaml --data-root /path/data --output-dir ../hbcl
python trainNet.py export --config ../hbcl/resolved_config.json --checkpoint ../hbcl/HBCL.pt --data-root /path/data --output-dir ../features --device cpu
```

Static training writes `HBCL.pt`, `training_summary.json` and
`resolved_config.json`. Dynamic training writes `dynamic.pt` and
`dynamic_training_summary.json`; use `dynamic.pt` in the export command.
Export writes `raw_graph.npy`, `message_graph.npy`, `node_states.npy`,
`hierarchy_states.npy`, `predictions.npy` and `metadata.json`.

| Stage | Required inputs | Main outputs/configuration |
| --- | --- | --- |
| `cluster` | Causal array manifest with hashes, axes, splits and export metadata | Assignments under `selected/`, selection results and `src.features.npz`; `src/configs/netsim/clustering_netsim.yaml` |
| `assignment` | FeaturePackage manifest, config and `--num-clusters` | Soft/hard assignment and training records; `src/configs/netsim/assignment_netsim_main.yaml` |
| `rhip` | Stage-specific data manifest, assignment manifest and config; parent manifests for reported runs | Reconstruction arrays and stage checkpoints; PNC RHIP configs below |

The generic `cluster` and `assignment` commands require their respective
manifests. `export` produces arrays and metadata, so prepare the manifest and
explicit splits before using these commands. The integrated `netsim` command
handles its own stage transitions. Its reported workflow and the generic
FeaturePackage trainer have different input and selection protocols.

Static training consumes `[T,N,F]`. Dynamic training consumes prepared
`[window,N,T,F]` arrays and additionally requires `--splits /path/splits.npz`, with
integer `train`, `validation`, `test` window-index arrays and aligned `subject_ids`.
Subject sets must be disjoint. Normalize dynamic inputs upstream using only the
training subjects. Exports retain window and within-window time axes; aggregate
only with the actual window starts and reset boundaries.

RHIP supports cached-state residual learning and joint training with feedback
on/off through the separate PNC configurations. Node hidden dimension, hierarchy
hidden dimension and residual rank are explicit (`50/50/16` in those configs).
The CLI requires hashed input/assignment manifests, subject splits and reset-safe
chunk records; reported stages also require their parent checkpoint manifests.
The public Python APIs are `fit_static_causal`, `fit_dynamic_causal`,
`train_residual_stage` and `train_joint_stage` in `src/training`.

### Preparing RHIP inputs

All arrays are finite float32 NPY files. Let `B` be the number of chunks,
`T` the chunk length, `N` the node count and `H` the node hidden dimension:

| Array | Residual stage | Joint stage |
| --- | --- | --- |
| Node input | `node_states`: `[B,T,N,H]` | `node_inputs`: `[B,N,T,F]` |
| `teacher_graph` | `[B,T,N,N]` raw teacher probabilities | Same |
| `target` | `[B,T,N]` next-step node targets | Same |
| Assignment | `[N,K]` with nonnegative row mass and full column rank | Same assignment |

Prepare these files beside their JSON manifests, using paths relative to each
manifest. Hash the saved file bytes with
`hashlib.sha256(Path(filename).read_bytes()).hexdigest()`.
Each data `arrays` entry is `{"path": "target.npy", "sha256": "FILE_HASH", "dtype": "float32", "shape": [B,T,N]}`;
replace symbolic dimensions with actual integers. A data manifest contains:

- `schema_version: 1`, `artifact_type: "hbcl.inverse.data.v1"`, `dataset_id`;
- `arrays`: exactly the three stage-specific arrays in the table;
- `grouping_key`, e.g. `"subject_id"`; unique `sample_ids` and aligned
  `sample_group_ids`, each of length `B`;
- `split_indices`: nonempty `train`, `validation`, `test` index lists that
  partition all chunks, with disjoint subject/group sets;
- `chunking`: `policy: "reset_safe_no_crossing"`, `chunk_length: T`,
  `reset_boundaries`, `source_intervals` (`B` half-open `[start,end]` pairs),
  `reset_ids` (`B` strings), and `source_manifest` with `path` and `sha256`.

The separate chunk-source JSON contains `schema_version: 1`,
`artifact_type: "hbcl.inverse.chunk_source.v1"`, `dataset_id`, `grouping_key`,
`sample_group_ids`, `total_length`, `reset_boundaries`, `source_intervals` and
`reset_ids`. These shared fields must match the data manifest. Boundaries start
at 0 and end at `total_length`; each interval has length `T` and lies entirely
inside one reset segment. Keep actual acquisition/window boundaries when preparing
these records. The exact reader is [`train_reconstruction.py`](src/training/train_reconstruction.py).

The assignment manifest contains `schema_version: 1`,
`artifact_type: "hbcl.assignment.v1"`, `assignment_source`, `path`, `sha256`,
`dtype: "float32"` and `shape: [N,K]`.

For the supplied `reported_experiment` configs, prepare trained base and hierarchy
parent checkpoints in the `hbcl.inverse.parent.v1` format. Their
`model_state_dict` keys and shapes must match the RHIP submodules:

- `base_parent`: `node_recurrent`, `node_predictor`, `initial_node_hidden`;
- `hierarchy_parent`: `hierarchy_encoder`, `hierarchy_head`,
  `hierarchy_predictor`, `initial_hierarchy_hidden`, `initial_flow_logits`.

Each checkpoint payload has `format_version`, `checkpoint_kind` and
`model_state_dict`. Its reference JSON has `schema_version: 1`,
`artifact_type: "hbcl.inverse.checkpoint_ref.v1"`, `checkpoint_kind`, `path`
and `sha256`. A standard `HBCL.pt` cannot directly substitute for a RHIP parent
checkpoint because the model assembly and checkpoint format differ.

Run the residual stage first:

```bash
python trainNet.py rhip --manifest /path/residual_data.json --assignment /path/assignment.json --config src/configs/pnc/rhip_rest_strict.yaml --base-parent-manifest /path/base_parent.json --hierarchy-parent-manifest /path/hierarchy_parent.json --output-dir ../rhip_residual
```

Then create a checkpoint-reference JSON pointing to the residual stage's
`inverse_inference_best.pt`, with `checkpoint_kind: "inference_best"`, and run:

```bash
python trainNet.py rhip --manifest /path/joint_data.json --assignment /path/assignment.json --config src/configs/pnc/rhip_rest_strict_joint.yaml --base-parent-manifest /path/base_parent.json --hierarchy-parent-manifest /path/hierarchy_parent.json --stage1-handoff-manifest /path/stage1_best.json --output-dir ../rhip_joint
```

Use the same parents and assignment across both stages. To run the feedback-off
control, use `rhip_rest_strict_feedback_off.yaml` with a separate output directory.
The current RHIP stage trainer runs on CPU. For a data-free interface check,
use `examples.self_check` above.

Calling `HBCL` as `model(x, S, structured=True)` returns predictions, raw/message graphs and
node/hierarchy states. Graph[t] precedes the corresponding hierarchy update.
Old Python class aliases are omitted; parameter keys remain compatible with the
verified tensor state dictionaries. New artifact schemas use the `hbcl` prefix.

## Analysis and plotting

```bash
python trainNet.py classify --graphs /path/subject_graphs.npy --labels /path/binary_labels.npy --n-select 1000 --output-dir ../classification
python -m src.analysis.attribution --help
```

Classification takes one graph per subject `[subjects,N,N]`. It retains repeated
five-fold evaluation with feature selection and scaling inside training folds.
Use the representation-specific feature count (e.g. 150 for a 13-system graph).
Graph estimation itself is not refitted within these classifier folds.

- `analysis.statistics`: subject-level permutation tests, bootstrap intervals,
  Hedges g, BH correction and temporal organization metrics.
- `analysis.multiscale`, `cohort_separation`, `reconstruction`, `temporal`:
  cross-scale summaries, SSIM/JSD, graph recovery and temporal summaries.
- `analysis.attribution`: ROI/pair contributions and CSV exports for PNC arrays.
- `analysis.plotting`: graph matrices, trajectories, subject distributions,
  ranked contributions and K-selection plots; journal layout details are omitted.

All these modules live under `src/`. Their functions accept arrays or explicit
paths. Retain subject IDs, source graph orientation, window starts and normalization
metadata when preparing data. PNC access remains subject to the data provider's terms.

## Verification scope

The core migration is checked against existing unit tests and frozen numerical
fixtures. The NetSim pipeline has a new short end-to-end check; Power prior is
numerically compared with the local formal implementation. These checks do not
constitute a new full PNC retraining or a rerun of every manuscript result.
The historical distinction between reported graph/loss semantics and alternative
paper-equation settings remains explicit; this release does not silently change
sigmoid placement or the definition of the hierarchical flow.


## Code organization notes

The four published clustering alternatives share `src/hierarchy/reported_clustering.py`.
Reported NetSim/PNC assignment initialization and loss reductions live in
`src/hierarchy/reported_objectives.py`; `power.py` contains only the prior-guided
training loop. Its Python entry is `learn_power_hierarchy(features, K, seed, config)`.
The CLI and YAML configuration are unchanged.

The generic FeaturePackage APIs (`clustering.py`, `losses.py`) retain their own
input/selection contract. They are not interchangeable with the reported-protocol
functions solely because they have similar names. Temporal measures are defined
once in `analysis/temporal.py`; `analysis/statistics.py` handles group inference.
Array-axis checks, subject split checks and resume provenance checks are retained
because a mismatch can silently change a scientific result.
