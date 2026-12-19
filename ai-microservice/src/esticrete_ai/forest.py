"""Pickle'sız Random Forest: sklearn ağaçlarının düğüm dizileri npz'ye yazılır, tahmin saf numpy ile.

Eğitim sklearn'le (`RandomForestRegressor`), saklama ve tahmin bizde: her ağaç için sol / sağ çocuk, bölme
sütunu, eşik ve yaprak değeri. Ağaçlar düz dizilerde art arda durur (`node_offsets` ağaç sınırları).
sklearn'deki gibi girdi float32'ye çevrilip `değer <= eşik` ile sola gidilir; orman tahmini ağaçların
ortalamasıdır. Boş hücre önce eğitim medyanıyla doldurulur (ağaçlar boş hücre görmez). Tahminler sklearn'le
aynıdır (test, `n_jobs=1`).
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

FOREST_ARRAYS = ("fill_values", "node_offsets", "left", "right", "split_feature", "threshold", "leaf_value")
LEAF = -1


def medians(x: np.ndarray) -> np.ndarray:
    """Sütun medyanları; tamamen boş sütunda 0."""
    out = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        col = x[:, j][~np.isnan(x[:, j])]
        out[j] = float(np.median(col)) if len(col) else 0.0
    return out


def fill(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(x), values, x)


@dataclass(frozen=True)
class Forest:
    fill_values: np.ndarray
    node_offsets: np.ndarray
    left: np.ndarray
    right: np.ndarray
    split_feature: np.ndarray
    threshold: np.ndarray
    leaf_value: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, seed: int = 0, n_jobs: int = -1, **params) -> "Forest":
        """params: RandomForestRegressor ayarları (ör. n_estimators, min_samples_leaf, max_features)."""
        x = np.asarray(x, dtype=float)
        values = medians(x)
        rf = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params).fit(fill(x, values), y)
        return cls.from_sklearn(rf, values)

    @classmethod
    def from_sklearn(cls, rf: RandomForestRegressor, fill_values: np.ndarray) -> "Forest":
        parts = {k: [] for k in ("left", "right", "split_feature", "threshold", "leaf_value")}
        offsets = [0]
        for est in rf.estimators_:
            tree = est.tree_
            parts["left"].append(tree.children_left)
            parts["right"].append(tree.children_right)
            parts["split_feature"].append(tree.feature)
            parts["threshold"].append(tree.threshold)
            parts["leaf_value"].append(tree.value[:, 0, 0])
            offsets.append(offsets[-1] + tree.node_count)
        ints = ("left", "right", "split_feature")
        return cls(
            fill_values=np.asarray(fill_values, dtype=float),
            node_offsets=np.asarray(offsets, dtype=np.int64),
            **{k: np.concatenate(v).astype(np.int64 if k in ints else float) for k, v in parts.items()},
        )

    @property
    def n_trees(self) -> int:
        return len(self.node_offsets) - 1

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = fill(np.asarray(x, dtype=float), self.fill_values).astype(np.float32)
        n = len(x)
        total = np.zeros(n)
        rows = np.arange(n)
        for t in range(self.n_trees):
            a, b = self.node_offsets[t], self.node_offsets[t + 1]
            left, right = self.left[a:b], self.right[a:b]
            feature, threshold = self.split_feature[a:b], self.threshold[a:b]
            node = np.zeros(n, dtype=np.int64)
            active = left[node] != LEAF
            while active.any():
                idx = rows[active]
                cur = node[idx]
                go_left = x[idx, feature[cur]] <= threshold[cur]
                node[idx] = np.where(go_left, left[cur], right[cur])
                active[idx] = left[node[idx]] != LEAF
            total += self.leaf_value[a:b][node]
        return total / self.n_trees

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in FOREST_ARRAYS}

    @classmethod
    def from_arrays(cls, arrays: dict) -> "Forest":
        ints = ("node_offsets", "left", "right", "split_feature")
        return cls(
            **{k: np.asarray(arrays[k], dtype=np.int64 if k in ints else float) for k in FOREST_ARRAYS}
        )
