"""严格因果的历史点击流与指针的参考实现。手写时不要看；写完后用 `uv run drill diff causal_history --ref` 对照。"""

import numpy as np


def build_causal_hist_end_idx(
    user_ids: np.ndarray,
    time_ms: np.ndarray,
    is_click: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], np.ndarray]:
    user_ids = np.asarray(user_ids)
    time_ms = np.asarray(time_ms)
    is_click = np.asarray(is_click)

    # 1. 提取扁平点击流；输入已按 (user_id, time_ms) 升序，掩码过滤保持相对顺序不变
    mask = is_click == 1
    click_user_ids = user_ids[mask]
    click_time_ms = time_ms[mask]

    # 2. 定位每个用户在点击流与曝光日志中的连续区间 [start, start + count)
    unique_click_u, click_starts, click_counts = np.unique(
        click_user_ids, return_index=True, return_counts=True
    )
    user_click_bounds: dict[int, tuple[int, int]] = {
        int(u): (int(s), int(s + c))
        for u, s, c in zip(unique_click_u, click_starts, click_counts)
    }

    unique_log_u, log_starts, log_counts = np.unique(
        user_ids, return_index=True, return_counts=True
    )
    hist_end_idx = np.zeros(len(user_ids), dtype=np.int32)
    user_click_start: dict[int, int] = {}

    for u, ls, lc in zip(unique_log_u, log_starts, log_counts):
        u_int = int(u)
        if u_int not in user_click_bounds:
            # 从未点击过的冷启动用户：起止指针均为 0，使切片为空
            user_click_start[u_int] = 0
            hist_end_idx[ls : ls + lc] = 0
            continue
        cs, ce = user_click_bounds[u_int]
        user_click_start[u_int] = cs
        # 必须用 side="left" 保证严格小于（click_time < t），防止自身与同毫秒批次泄露；
        # searchsorted 返回的是该用户子区间内的相对偏移，必须加回 cs 才是全局点击流下标
        rel_pos = np.searchsorted(
            click_time_ms[cs:ce], time_ms[ls : ls + lc], side="left"
        )
        hist_end_idx[ls : ls + lc] = (cs + rel_pos).astype(np.int32)

    return click_user_ids, click_time_ms, user_click_start, hist_end_idx
