# Node2Vec Embedding Comparison

This project compares a custom Node2Vec implementation with the reference
`node2vec` Python package on the Zachary Karate Club graph.

## Implementations

- `node2vec_impl/` contains the custom Node2Vec model, random walks,
  preprocessing in `data.py`, and Skip-gram losses.
- `training/node2vec_trainer.py` contains the Skip-gram optimization loop.
- `Node2Vec.prepare_data()` lets evaluation reuse the same walks and sampled
  pairs across multiple model runs; `fit()` still prepares them automatically
  when no prepared data is passed.
- `main.py` trains both implementations with the same graph and comparable
  hyperparameters.
- `test.py` evaluates both embedding sets with repeated logistic-regression
  classification using the known Karate Club labels.

## Community Detection

- `models/dmon.py` implements the DMoN assignment GCN.
- `training/dmon_trainer.py` prepares graph tensors separately and trains DMoN
  with the full-batch modularity and collapse objective.
- `detection_dmon.py` compares DMoN, Leiden, and Node2Vec + community head on
  Football over 10 seeds. The Node2Vec settings match `detection.py`.

Run the comparison with:

```bash
python detection_dmon.py
```

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The `node2vec` package uses gensim internally. Install it explicitly if your
package manager does not install it automatically:

```bash
pip install gensim
```

## Usage

Generate embeddings with both implementations:

```bash
python main.py
```

This creates:

- `karate_embeddings_custom.npy`
- `karate_embeddings_original.npy`
- `karate_node_ids.npy`

Evaluate both embedding sets:

```bash
python test.py
```

The evaluator uses 30 stratified train/test splits and reports mean accuracy
and F1 score with standard deviations.

## Example Results

Using the current configuration:

```text
Custom    | Accuracy: 0.9788 +/- 0.0385 | F1: 0.9807 +/- 0.0352
Original  | Accuracy: 0.9788 +/- 0.0385 | F1: 0.9797 +/- 0.0369
```

## Main Hyperparameters

| Parameter | Value |
| --- | ---: |
| Embedding dimension | 128 |
| Walks per node | 10 |
| Walk length | 80 |
| Context size | 5 |
| Negative samples | 5 |
| Return parameter `p` | 1.0 |
| In-out parameter `q` | 1.0 |

Generated NumPy arrays, model outputs, Python caches, virtual environments,
and IDE files are excluded by `.gitignore`.
