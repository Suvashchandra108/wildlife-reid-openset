import numpy as np

from reid.arcface import project, train_arcface
from reid.metrics import nearest_gallery, topk_accuracy


def test_arcface_separates_noisy_clusters():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(5, 32))
    labels = np.repeat(np.arange(5), 20).astype(str)
    x = centres[labels.astype(int)] + 1.5 * rng.normal(size=(100, 32))
    head = train_arcface(x.astype(np.float32), labels, epochs=60)
    z = project(head, x.astype(np.float32))
    assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
    # leave-one-out nearest neighbour on the training clusters
    hits = []
    for i in range(len(z)):
        m = np.arange(len(z)) != i
        ids, _ = nearest_gallery(z[i:i + 1], z[m], labels[m], k=1)
        hits.append(ids[0, 0] == labels[i])
    assert np.mean(hits) > 0.9
    assert topk_accuracy(labels[:1], ids, 1) in (0.0, 1.0)
