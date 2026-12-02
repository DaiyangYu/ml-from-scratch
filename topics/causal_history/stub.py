"""严格因果的历史点击流与批量切片。要求见同目录下的 README.md。"""

import numpy as np


def build_causal_hist_end_idx(
    user_ids: np.ndarray,
    time_ms: np.ndarray,
    is_click: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], np.ndarray]:
    raise NotImplementedError


def slice_click_history_batch(
    click_video_ids: np.ndarray,
    user_start: np.ndarray,
    batch_user_ids: np.ndarray,
    batch_hist_end_idx: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    raise NotImplementedError
