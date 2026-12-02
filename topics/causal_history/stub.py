"""严格因果的历史点击流与指针。要求见同目录下的 README.md。"""

import numpy as np


def build_causal_hist_end_idx(
    user_ids: np.ndarray,
    time_ms: np.ndarray,
    is_click: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], np.ndarray]:
    raise NotImplementedError
