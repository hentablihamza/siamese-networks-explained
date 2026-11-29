# Siamese Networks, Explained

**A short, figure-rich walkthrough of Siamese networks for similarity learning: architecture, pair and triplet preparation, contrastive and triplet losses, a tiny PyTorch training loop, and a small chemistry example with RDKit. 5 notebooks, every figure computed live, all runnable in your browser on Google Colab.**

[![CI](https://github.com/hentablihamza/siamese-networks-explained/actions/workflows/ci.yml/badge.svg)](https://github.com/hentablihamza/siamese-networks-explained/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/siamese-networks-explained/blob/main/notebooks/01_what_is_siamese.ipynb)

## Why this repo

A classifier answers *“what class is this?”*. A Siamese network answers *“are these two the same?”*. That is the right question for face verification, signature checks, duplicate detection, and — in chemistry — telling whether two molecules are likely to share an activity, even when you have only a handful of examples of a new series.

Most explanations stop at a diagram or jump straight to a library call. This one is **short and visual**:

- the architecture is drawn, then built in PyTorch, with **shared weights shown explicitly**;
- pairs and triplets are built from a tiny bundled dataset, and we split **by class** so identities cannot leak;
- contrastive and triplet losses are written by hand and plotted, including the effect of the margin;
- a full training loop runs in a few seconds on a CPU, and the 2-D embedding is plotted **directly** (no t-SNE) before, during and after training;
- the same recipe is repeated on **47 well-known drugs**, comparing the learned distance with Tanimoto similarity.

No GPU, no downloads, no API keys. Digits come from scikit-learn’s bundled `load_digits`; molecules live in `data/molecules.csv`.

## The story in figures

**1. The idea.** A classifier has a fixed list of classes. A Siamese network computes a distance between two embeddings, using **one encoder twice** (shared weights $W$).

| Classifier vs. Siamese | The architecture |
|---|---|
| ![classifier vs siamese](docs/figures/01_classifier_vs_siamese.png) | ![architecture](docs/figures/01_architecture.png) |

**2. How it is implemented.** Tensor shapes through the forward pass, and how to build positive / negative pairs from 8×8 handwritten digits.

| Shape walk-through | Example pairs |
|---|---|
| ![shapes](docs/figures/02_shape_walkthrough.png) | ![pairs](docs/figures/02_example_pairs.png) |

**3. The losses.** Contrastive loss pulls same-class pairs to distance 0 and pushes different-class pairs past a margin $m$. Triplet loss only cares about the *relative* gap $d_- \ge d_+ + m$. Both are enough to unmix a toy 2-D cloud in a few gradient steps.

| Contrastive loss vs. distance | Toy embeddings, before and after |
|---|---|
| ![contrastive](docs/figures/03_contrastive_vs_distance.png) | ![toy 2d](docs/figures/03_toy_2d_embeddings.png) |

**4. Training on digits.** A tiny MLP is trained on digits 0–6. The 2-D embedding organises itself; a threshold on the distance gives pair accuracy on held-out images of the same classes. On held-out images of digits 0–6, a simple distance threshold reaches about 92% pair accuracy. Digits 7, 8 and 9 are reserved for a one-shot test.

![embedding snapshots](docs/figures/04_embedding_snapshots.png)

![distance histogram](docs/figures/04_distance_histogram.png)

**5. A small chemistry example.** 47 drugs in six therapeutic classes, represented as Morgan fingerprints. A Siamese MLP learns a 2-D embedding of “same class”, which we compare with Tanimoto similarity and inspect as nearest-neighbour molecule grids.

| Learned embedding | Tanimoto vs. learned distance |
|---|---|
| ![chem embedding](docs/figures/05_embedding_and_loss.png) | ![tanimoto vs learned](docs/figures/05_tanimoto_vs_learned.png) |

## Who this is for

- **Students and researchers** who want a concrete, runnable picture of metric learning, not just the formula.
- **Cheminformaticians** who already use Tanimoto and want to see what a learned similarity looks like on a tiny, honest example.
- **Teachers** who need a short lecture module with figures that come from executed code.

You need basic Python, NumPy and a little PyTorch. The chemistry notebook also uses RDKit.

## Syllabus

Click a badge to open a notebook in Colab, or browse [`notebooks/`](notebooks).

| # | Notebook | You will… | Colab |
|---|----------|-----------|-------|
| 01 | [What is a Siamese network?](notebooks/01_what_is_siamese.ipynb) | Contrast classification with similarity, see the one-shot problem, and read the twin-encoder architecture | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/siamese-networks-explained/blob/main/notebooks/01_what_is_siamese.ipynb) |
| 02 | [Implementation](notebooks/02_implementation.ipynb) | Build the encoder in PyTorch, prove the weights are shared, follow the shapes, and prepare pairs and triplets without class leakage | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/siamese-networks-explained/blob/main/notebooks/02_implementation.ipynb) |
| 03 | [Loss functions](notebooks/03_loss_functions.ipynb) | Write contrastive and triplet loss by hand, plot the margin, and watch a toy 2-D cloud separate | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/siamese-networks-explained/blob/main/notebooks/03_loss_functions.ipynb) |
| 04 | [Training](notebooks/04_training.ipynb) | Run the training loop on `load_digits`, read loss and embedding snapshots, choose a threshold, and try one-shot on held-out digits | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/siamese-networks-explained/blob/main/notebooks/04_training.ipynb) |
| 05 | [A small chemistry example](notebooks/05_chemistry_example.ipynb) | Train a Siamese MLP on Morgan fingerprints of 47 drugs, compare with Tanimoto, and inspect nearest neighbours | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/siamese-networks-explained/blob/main/notebooks/05_chemistry_example.ipynb) |

## How to run

**Google Colab.** Open any notebook from the table above. The first cell installs what is missing and clones this repository so the shared helper is on the path.

**Locally.**

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook notebooks/01_what_is_siamese.ipynb
```

CPU PyTorch is enough; every model in this repo trains in a few seconds.

## Repository layout

```text
siamese.py            reusable encoder, pair/triplet samplers, losses, plots
notebooks/            the five course notebooks
data/molecules.csv    47 hand-picked drugs (see data/README.md)
docs/figures/         every figure in this README, generated by the notebooks
```

## Author

**Hamza Hentabli, Ph.D.**
- Google Scholar: https://scholar.google.com/citations?user=-7dUlnMAAAAJ
- ORCID: [0000-0002-9530-2815](https://orcid.org/0000-0002-9530-2815)
- LinkedIn: https://www.linkedin.com/in/hentabli-hamza/

### Related repositories

- [fingerprint-similarity-guide](https://github.com/hentablihamza/fingerprint-similarity-guide) — which molecular fingerprint and similarity metric to use, backed by benchmarks
- [gnn-for-molecules](https://github.com/hentablihamza/gnn-for-molecules) — graph neural networks for molecules
- [practical-cheminformatics-course](https://github.com/hentablihamza/practical-cheminformatics-course) — hands-on cheminformatics with RDKit
- [practical-nlp-course](https://github.com/hentablihamza/practical-nlp-course) — a hands-on course in classical natural language processing
- [attention-explained](https://github.com/hentablihamza/attention-explained) — the attention mechanism and transformers, step by step

## Citation

If you use these materials, please cite them via [`CITATION.cff`](CITATION.cff) (GitHub’s
“Cite this repository” button).
