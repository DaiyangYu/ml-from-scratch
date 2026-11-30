"""K-means 的参考实现。手写时不要看；写完后用 `uv run drill diff kmeans --ref` 对照。"""

import numpy as np


def assign(X, centers):
    # ||x - c||² = ||x||² + ||c||² - 2 x·c：走矩阵乘 BLAS 且中间矩阵只有 [n, k]。
    # 切忌写 (X[:, None, :] - centers[None, :, :]) ** 2，三维广播 [n, k, d] 在簇数和维度较大时会直接内存溢出
    x_norm2 = (X ** 2).sum(axis=1, keepdims=True)  # [n, 1]
    c_norm2 = (centers ** 2).sum(axis=1)           # [k]
    distances = x_norm2 + c_norm2 - 2.0 * (X @ centers.T)
    return distances.argmin(axis=1)


def kmeans(X, init_centers, max_iters=100):
    X = np.asarray(X, dtype=float)
    centers = np.array(init_centers, dtype=float)  # np.array 会复制，不改动调用者传入的数组
    k = len(centers)
    for _ in range(max_iters):
        labels = assign(X, centers)
        # 用 bincount + add.at 一次遍历累加各簇样本和，复杂度 O(n·d)，避免 for j in range(k): X[labels == j] 的 O(k·n) 扫描
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, X)

        new_centers = centers.copy()  # 先复制：空簇（counts == 0）的中心保持不变，避免除以 0 得到 nan
        non_empty = counts > 0
        new_centers[non_empty] = sums[non_empty] / counts[non_empty, None]
        if np.allclose(new_centers, centers, rtol=0.0, atol=1e-12):
            centers = new_centers
            break
        centers = new_centers
    # 循环里的 labels 是按更新前的中心分配的，返回前要按最终的中心再分配一次
    return centers, assign(X, centers)
