"""严格因果的历史点击流与批量切片的参考实现。手写时不要看；写完后用 `uv run drill diff causal_history --ref` 对照。"""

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


def slice_click_history_batch(
    click_video_ids: np.ndarray,
    user_start: np.ndarray,
    batch_user_ids: np.ndarray,
    batch_hist_end_idx: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    click_video_ids = np.asarray(click_video_ids, dtype=np.int32)
    user_start = np.asarray(user_start, dtype=np.int32)
    batch_user_ids = np.asarray(batch_user_ids, dtype=np.int32)
    batch_hist_end_idx = np.asarray(batch_hist_end_idx, dtype=np.int32)

    batch_size = len(batch_user_ids)
    # 兜底：batch 为空、seq_len 为 0、或全局点击流为空时，下标 0 不合法，直接返回全 0
    if batch_size == 0 or seq_len == 0 or click_video_ids.size == 0:
        return (
            np.zeros((batch_size, seq_len), dtype=np.int32),
            np.zeros((batch_size, seq_len), dtype=np.float32),
        )

    starts = user_start[batch_user_ids]
    ends = batch_hist_end_idx
    avail = np.maximum(ends - starts, 0)
    lengths = np.minimum(avail, seq_len)
    # 超长时截取最近的 seq_len 条，起点是 ends - lengths 而不是 starts
    begins = ends - lengths

    pos = np.arange(seq_len, dtype=np.int32)
    # 广播构造 [B, seq_len] 掩码：位置 0 .. length-1 为有效位，右侧补齐位为 False
    mask = pos[None, :] < lengths[:, None]
    # 两步 where 实现安全 gather：先用合法下标 0 防越界，再把补齐位洗回 0（<PAD>）
    gather_idx = np.where(mask, begins[:, None] + pos[None, :], 0)
    hist_vid = np.where(mask, click_video_ids[gather_idx], 0).astype(np.int32, copy=False)
    hist_mask = mask.astype(np.float32)
    return hist_vid, hist_mask
