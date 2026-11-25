"""The public cytology benchmark distributed with scikit-learn."""
from __future__ import annotations

import hashlib
import numpy as np
from sklearn.datasets import load_breast_cancer


def load_wdbc() -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """Return WDBC and SHA-256 digest. Malignant=1, benign=0.

    This dataset consists of numeric FNA cytology descriptors, not mammograms.
    It requires no network connection or patient record downloads.
    """
    dataset = load_breast_cancer()
    X = np.asarray(dataset.data, dtype=np.float64)
    y = np.asarray(dataset.target == 0, dtype=np.int64)
    assert X.shape == (569, 30)
    assert int(y.sum()) == 212
    names = [str(x) for x in dataset.feature_names]
    fingerprint = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()
    return X, y, names, fingerprint
