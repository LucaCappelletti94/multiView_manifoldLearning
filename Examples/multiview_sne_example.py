"""Runnable example for mSNE and multi_SNE on small multi-view benchmarks.

Loads a bundled .mat dataset (MSRC_v1 or 3sources), standardises each view,
runs m-SNE and multi-SNE, reports silhouette and adjusted Rand against the true
labels, and saves a scatter of each embedding coloured by class.

Run from the repository root:

    python Examples/multiview_sne_example.py MSRC_v1
    python Examples/multiview_sne_example.py 3sources
"""
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Functions.SNE import mSNE, multi_SNE  # noqa: E402
from sklearn.metrics import silhouette_score, adjusted_rand_score  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

DATASETS = {
    "MSRC_v1": {"xk": "fea", "yk": "gt", "perplexity": 20},
    "3sources": {"xk": "X", "yk": "Y", "perplexity": 15},
}


def load(name):
    cfg = DATASETS[name]
    here = os.path.dirname(os.path.abspath(__file__))
    m = sio.loadmat(os.path.join(here, "data", name + ".mat"))
    cell = m[cfg["xk"]]
    cell = cell[0] if cell.shape[0] == 1 else cell.ravel()
    views = np.empty(len(cell), dtype=object)
    for i, v in enumerate(cell):
        v0 = v[0] if (isinstance(v, np.ndarray) and v.dtype == object) else v
        d = v0.toarray() if sp.issparse(v0) else np.asarray(v0)
        d = np.asarray(d, dtype=float)
        # Standardise per feature: mSNE/multi_SNE do no internal scaling, so
        # raw features would blow up PCA and the Gaussian kernel.
        sd = d.std(axis=0)
        sd[sd == 0] = 1.0
        views[i] = (d - d.mean(axis=0)) / sd
    labels = np.asarray(m[cfg["yk"]]).ravel().astype(int)
    return views, labels, cfg


def score(Y, labels):
    Y = np.asarray(Y, dtype=float)
    km = KMeans(n_clusters=len(np.unique(labels)), n_init=10,
                random_state=0).fit_predict(Y)
    return silhouette_score(Y, labels), adjusted_rand_score(labels, km)


def main(name):
    views, labels, cfg = load(name)
    perp = cfg["perplexity"]
    print("%s: %d views, %d samples, %d classes"
          % (name, len(views), len(labels), len(np.unique(labels))))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (title, fn) in zip(axes,
                               (("mSNE", mSNE), ("multi_SNE", multi_SNE))):
        # Fresh deep copy per run: multiPCA mutates its input views in place.
        fresh = np.empty(len(views), dtype=object)
        for i in range(len(views)):
            fresh[i] = np.array(views[i], dtype=float)
        np.random.seed(42)  # reproducible embedding initialisation
        Y = fn(fresh, 2, 50, perp, 1000)
        sil, ari = score(Y, labels)
        print("  %-10s silhouette %.3f  ARI %.3f" % (title, sil, ari))
        Y = np.asarray(Y, dtype=float)
        ax.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=14)
        ax.set_title("%s  silhouette %.3f  ARI %.3f" % (title, sil, ari))
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("%s multi-view SNE" % name)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "figures", name + "_example.png")
    fig.savefig(out, dpi=110)
    print("  wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "MSRC_v1")
