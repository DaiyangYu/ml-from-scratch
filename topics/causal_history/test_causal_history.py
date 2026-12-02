"""严格因果的历史点击流与批量切片的测试。"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from causal_history import build_causal_hist_end_idx, slice_click_history_batch
from causal_history_ref import (
    build_causal_hist_end_idx as reference_build,
    slice_click_history_batch as reference_slice,
)


def expected_history_by_definition(user_ids, time_ms, is_click):
    """按定义逐样本扫描：返回每条曝光样本严格早于当前时间戳的同用户点击时间列表。"""
    clicks = [
        (int(u), int(t))
        for u, t, c in zip(user_ids, time_ms, is_click)
        if int(c) == 1
    ]
    per_sample = []
    for u, t in zip(user_ids, time_ms):
        u_int, t_int = int(u), int(t)
        per_sample.append([ct for cu, ct in clicks if cu == u_int and ct < t_int])
    return clicks, per_sample


def slice_batch_by_definition(
    click_video_ids, user_start, batch_user_ids, batch_hist_end_idx, seq_len
):
    """按定义逐样本切片：取每个样本最近 seq_len 条点击并右侧补 0。"""
    batch_size = len(batch_user_ids)
    hist_vid = np.zeros((batch_size, seq_len), dtype=np.int32)
    hist_mask = np.zeros((batch_size, seq_len), dtype=np.float32)
    for i, (u, end) in enumerate(zip(batch_user_ids, batch_hist_end_idx)):
        start = int(user_start[int(u)])
        end_int = int(end)
        avail = max(end_int - start, 0)
        length = min(avail, seq_len)
        if length > 0:
            hist_vid[i, :length] = click_video_ids[end_int - length : end_int]
            hist_mask[i, :length] = 1.0
    return hist_vid, hist_mask


def make_sorted_log(seed, n=200, num_users=15, click_rate=0.3, time_levels=None, user_stride=1):
    """生成按 (user_id, time_ms) 升序排列的模拟曝光日志。"""
    rng = np.random.default_rng(seed)
    user_ids = (rng.integers(0, num_users, n) * user_stride).astype(np.int32)
    if time_levels is None:
        time_ms = rng.integers(1_700_000_000_000, 1_700_000_100_000, n, dtype=np.int64)
    else:
        time_ms = 1_700_000_000_000 + rng.integers(0, time_levels, n, dtype=np.int64)
    is_click = (rng.random(n) < click_rate).astype(np.int8)

    order = np.lexsort((time_ms, user_ids))
    return user_ids[order], time_ms[order], is_click[order]


def assert_slices_match_definition(user_ids, time_ms, is_click, result):
    """独立校验：不依赖参考实现，直接按定义核对每一条样本切出的历史点击流。"""
    click_u, click_t, user_start, hist_end = result
    assert isinstance(click_u, np.ndarray), "click_user_ids 应为 numpy 数组"
    assert isinstance(click_t, np.ndarray), "click_time_ms 应为 numpy 数组"
    assert isinstance(user_start, dict), "user_click_start 应为字典"
    assert isinstance(hist_end, np.ndarray), "hist_end_idx 应为 numpy 数组"
    assert hist_end.shape == (len(user_ids),), f"hist_end_idx 形状应为 {(len(user_ids),)}，实际为 {hist_end.shape}"
    assert hist_end.dtype == np.int32, f"hist_end_idx 的 dtype 应为 int32，实际为 {hist_end.dtype}"

    clicks, expected_per_sample = expected_history_by_definition(user_ids, time_ms, is_click)
    assert len(click_u) == len(clicks), f"点击流长度应为 {len(clicks)}，实际为 {len(click_u)}"
    assert len(click_t) == len(clicks), f"点击时间戳长度应为 {len(clicks)}，实际为 {len(click_t)}"
    assert click_u.tolist() == [u for u, _ in clicks], "click_user_ids 与筛选出的点击记录不一致"
    assert click_t.tolist() == [t for _, t in clicks], "click_time_ms 与筛选出的点击记录不一致"

    expected_users = {int(u) for u in user_ids}
    actual_users = {int(u) for u in user_start.keys()}
    assert actual_users == expected_users, "user_click_start 的用户集合与日志中的用户不一致"

    click_users_set = {u for u, _ in clicks}
    for i, (u, t) in enumerate(zip(user_ids, time_ms)):
        u_int = int(u)
        start = int(user_start[u_int])
        end = int(hist_end[i])
        if u_int not in click_users_set:
            assert start == 0, f"未点击用户 {u_int} 的 user_click_start 应为 0，实际为 {start}"
            assert end == 0, f"未点击用户 {u_int} 的 hist_end_idx 应为 0，实际为 {end}"
        assert 0 <= start <= end <= len(click_t), (
            f"样本 {i}（用户 {u_int}）的指针越界或倒置：start={start}, end={end}, M={len(click_t)}"
        )
        sliced_users = click_u[start:end].tolist()
        sliced_times = click_t[start:end].tolist()
        assert all(su == u_int for su in sliced_users), (
            f"样本 {i}（用户 {u_int}）的历史切片混入了其他用户的点击：{sliced_users}"
        )
        assert sliced_times == expected_per_sample[i], (
            f"样本 {i}（用户 {u_int}, t={int(t)}）的历史点击时间不对："
            f"期望 {expected_per_sample[i]}，实际 {sliced_times}"
        )


def assert_batch_equal(actual, expected):
    hist_vid, hist_mask = actual
    exp_vid, exp_mask = expected
    assert isinstance(hist_vid, np.ndarray), "hist_vid 应为 numpy 数组"
    assert isinstance(hist_mask, np.ndarray), "hist_mask 应为 numpy 数组"
    assert hist_vid.shape == exp_vid.shape, f"hist_vid 形状应为 {exp_vid.shape}，实际为 {hist_vid.shape}"
    assert hist_mask.shape == exp_mask.shape, f"hist_mask 形状应为 {exp_mask.shape}，实际为 {hist_mask.shape}"
    assert hist_vid.dtype == np.int32, f"hist_vid 的 dtype 应为 int32，实际为 {hist_vid.dtype}"
    assert hist_mask.dtype == np.float32, f"hist_mask 的 dtype 应为 float32，实际为 {hist_mask.dtype}"
    assert np.array_equal(hist_vid, exp_vid), f"hist_vid 不正确：\n实际：{hist_vid}\n期望：{exp_vid}"
    assert np.array_equal(hist_mask, exp_mask), f"hist_mask 不正确：\n实际：{hist_mask}\n期望：{exp_mask}"


# ---------- build_causal_hist_end_idx ----------

def test_hand_computed_multi_user_and_same_ms():
    """手算用例：涵盖多用户偏移、冷启动用户、点击自身不穿越、同毫秒多曝光不泄露。"""
    # 用户 10：t=100(click), t=200(no), t=200(click), t=200(click), t=300(no)
    # 用户 20：t=150(no), t=250(no)  -> 冷启动无点击用户
    # 用户 30：t=50(no), t=100(click), t=150(click), t=150(no), t=400(no)
    user_ids = np.array([10, 10, 10, 10, 10, 20, 20, 30, 30, 30, 30, 30], dtype=np.int32)
    time_ms = np.array([100, 200, 200, 200, 300, 150, 250, 50, 100, 150, 150, 400], dtype=np.int64)
    is_click = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0], dtype=np.int8)

    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    click_u, click_t, user_start, hist_end = result

    assert click_u.tolist() == [10, 10, 10, 30, 30]
    assert click_t.tolist() == [100, 200, 200, 100, 150]
    assert user_start == {10: 0, 20: 0, 30: 3}
    # 用户 10 (cs=0): t=100 -> 0; t=200(x3) -> 1; t=300 -> 3
    # 用户 20 (无点击): 均为 0
    # 用户 30 (cs=3): t=50 -> 3; t=100 -> 3; t=150(x2) -> 4; t=400 -> 5
    assert hist_end.tolist() == [0, 1, 1, 1, 3, 0, 0, 3, 3, 4, 4, 5]
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


def test_self_click_and_same_timestamp_strict_causality():
    """同毫秒多条曝光且全部点击时，彼此都不应进入历史。"""
    user_ids = np.array([1, 1, 1, 1, 1], dtype=np.int32)
    time_ms = np.array([10, 10, 10, 20, 20], dtype=np.int64)
    is_click = np.array([1, 1, 1, 1, 0], dtype=np.int8)

    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    _, _, user_start, hist_end = result
    assert user_start == {1: 0}
    assert hist_end.tolist() == [0, 0, 0, 3, 3]
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


def test_empty_input():
    user_ids = np.array([], dtype=np.int32)
    time_ms = np.array([], dtype=np.int64)
    is_click = np.array([], dtype=np.int8)

    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    click_u, click_t, user_start, hist_end = result
    assert len(click_u) == 0 and len(click_t) == 0
    assert user_start == {}
    assert hist_end.shape == (0,) and hist_end.dtype == np.int32


def test_no_clicks_at_all():
    user_ids = np.array([1, 1, 5, 5, 5, 9], dtype=np.int32)
    time_ms = np.array([10, 20, 5, 10, 15, 100], dtype=np.int64)
    is_click = np.zeros(6, dtype=np.int8)

    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


def test_overlapping_timestamps_across_users():
    """后一个用户的时间戳远小于前一个用户：在全局 click_time_ms 上二分会立刻串扰。"""
    user_ids = np.array([1, 1, 2, 2, 2], dtype=np.int32)
    time_ms = np.array([1000, 2000, 10, 20, 30], dtype=np.int64)
    is_click = np.array([1, 1, 1, 0, 1], dtype=np.int8)

    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


def test_second_user_has_more_clicks_than_offset():
    """验证全局区间右边界是 cs + count 而非 count，且相对位置加回了 cs。"""
    user_ids = np.array([1, 1, 1, 2, 2, 2, 2], dtype=np.int32)
    time_ms = np.array([1, 2, 3, 10, 20, 30, 40], dtype=np.int64)
    is_click = np.array([1, 1, 1, 1, 1, 0, 0], dtype=np.int8)

    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    _, _, user_start, hist_end = result
    assert user_start == {1: 0, 2: 3}
    assert hist_end.tolist() == [0, 1, 2, 3, 4, 5, 5]
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matches_definition_random(seed):
    user_ids, time_ms, is_click = make_sorted_log(
        seed, n=180, num_users=20, click_rate=0.25, time_levels=None, user_stride=7
    )
    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


@pytest.mark.parametrize("seed, time_levels", [(4, 3), (5, 5), (6, 10)])
def test_matches_definition_dense_same_ms(seed, time_levels):
    """大量同毫秒曝光，检验严格因果性。"""
    user_ids, time_ms, is_click = make_sorted_log(
        seed, n=200, num_users=12, click_rate=0.35, time_levels=time_levels, user_stride=13
    )
    result = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    assert_slices_match_definition(user_ids, time_ms, is_click, result)


@pytest.mark.parametrize("seed, click_rate", [(7, 0.05), (8, 0.5), (9, 1.0)])
def test_matches_reference(seed, click_rate):
    user_ids, time_ms, is_click = make_sorted_log(
        seed, n=5000, num_users=300, click_rate=click_rate, time_levels=80, user_stride=3
    )
    actual = build_causal_hist_end_idx(user_ids, time_ms, is_click)
    expected = reference_build(user_ids, time_ms, is_click)

    assert np.array_equal(actual[0], expected[0]), "click_user_ids 与参考实现不一致"
    assert np.array_equal(actual[1], expected[1]), "click_time_ms 与参考实现不一致"
    assert actual[2] == expected[2], "user_click_start 与参考实现不一致"
    assert actual[3].dtype == np.int32, f"hist_end_idx 的 dtype 应为 int32，实际为 {actual[3].dtype}"
    assert np.array_equal(actual[3], expected[3]), "hist_end_idx 与参考实现不一致"


LARGE_CASE = """
import resource
import numpy as np
from causal_history import build_causal_hist_end_idx
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
rng = np.random.default_rng(42)
n, num_users = 800_000, 30_000
user_ids = rng.integers(0, num_users, n, dtype=np.int32)
time_ms = rng.integers(0, 100_000, n, dtype=np.int64)
is_click = (rng.random(n) < 0.2).astype(np.int8)
order = np.lexsort((time_ms, user_ids))
user_ids, time_ms, is_click = user_ids[order], time_ms[order], is_click[order]
click_u, click_t, user_start, hist_end = build_causal_hist_end_idx(user_ids, time_ms, is_click)
print(len(click_u), len(user_start), int(hist_end.sum(dtype=np.int64)))
"""


def test_large_input_is_fast_enough():
    """80 万样本、3 万用户：按区间切片 + 二分只需约 0.3s，逐用户全表掩码 O(U·N) 会超时。"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", LARGE_CASE],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=4,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("80 万样本、3 万用户在 4 秒内未算完，需要按用户连续区间定位 + 二分的 O(N log N) 写法，不能逐用户扫全表")
    error = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
    assert result.returncode == 0, f"大规模用例运行失败：{error}"

    rng = np.random.default_rng(42)
    n, num_users = 800_000, 30_000
    user_ids = rng.integers(0, num_users, n, dtype=np.int32)
    time_ms = rng.integers(0, 100_000, n, dtype=np.int64)
    is_click = (rng.random(n) < 0.2).astype(np.int8)
    order = np.lexsort((time_ms, user_ids))
    user_ids, time_ms, is_click = user_ids[order], time_ms[order], is_click[order]
    ref_cu, _, ref_us, ref_end = reference_build(user_ids, time_ms, is_click)

    actual_summary = result.stdout.strip().splitlines()[-1]
    expected_summary = f"{len(ref_cu)} {len(ref_us)} {int(ref_end.sum(dtype=np.int64))}"
    assert actual_summary == expected_summary, "大规模用例结果与参考实现不一致"


# ---------- slice_click_history_batch ----------

def test_slice_hand_computed():
    """手算用例：覆盖超长截最近、恰好等长、短于 seq_len 右补 0、冷启动空历史、流末尾防越界。"""
    # 用户 0 点击流：[11, 12, 13, 14, 15]（start=0）
    # 用户 1 无点击（start=0, end=0）
    # 用户 2 点击流：[21, 22]（start=5，紧贴全局点击流末尾 M=7）
    click_vids = np.array([11, 12, 13, 14, 15, 21, 22], dtype=np.int32)
    user_start = np.array([0, 0, 5], dtype=np.int32)
    batch_u = np.array([0, 0, 0, 1, 2, 2], dtype=np.int32)
    batch_end = np.array([5, 3, 2, 0, 7, 6], dtype=np.int32)

    actual = slice_click_history_batch(click_vids, user_start, batch_u, batch_end, seq_len=3)
    expected_vid = np.array(
        [
            [13, 14, 15],  # avail=5 > 3：截最近 3 条
            [11, 12, 13],  # avail=3 == 3
            [11, 12, 0],   # avail=2 < 3：右侧补 0，不能被 click_vids[0]=11 污染
            [0, 0, 0],     # 冷启动用户
            [21, 22, 0],   # 紧贴流末尾 M=7：下标 7 不能越界
            [21, 0, 0],    # 紧贴流末尾且只剩 1 条
        ],
        dtype=np.int32,
    )
    expected_mask = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert_batch_equal(actual, (expected_vid, expected_mask))


def test_slice_defensive_end_less_than_start():
    """即使传入 end < start，也应按 avail=0 安全返回全 0，不能产生负长度或越界。"""
    click_vids = np.array([101, 102, 103, 104], dtype=np.int32)
    user_start = np.array([0, 3], dtype=np.int32)
    batch_u = np.array([1, 0], dtype=np.int32)
    batch_end = np.array([1, 2], dtype=np.int32)  # 用户 1 的 end=1 < start=3

    actual = slice_click_history_batch(click_vids, user_start, batch_u, batch_end, seq_len=3)
    expected = slice_batch_by_definition(click_vids, user_start, batch_u, batch_end, seq_len=3)
    assert_batch_equal(actual, expected)


def test_slice_empty_click_stream():
    """全局点击流为空（M == 0）时，不能因索引哨兵 0 触发 IndexError。"""
    click_vids = np.array([], dtype=np.int32)
    user_start = np.array([0, 0, 0], dtype=np.int32)
    batch_u = np.array([0, 2, 1], dtype=np.int32)
    batch_end = np.array([0, 0, 0], dtype=np.int32)

    actual = slice_click_history_batch(click_vids, user_start, batch_u, batch_end, seq_len=4)
    expected = (np.zeros((3, 4), dtype=np.int32), np.zeros((3, 4), dtype=np.float32))
    assert_batch_equal(actual, expected)


def test_slice_empty_batch_and_zero_seq_len():
    click_vids = np.array([7, 8, 9], dtype=np.int32)
    user_start = np.array([0, 2], dtype=np.int32)

    empty_b = slice_click_history_batch(
        click_vids, user_start, np.array([], dtype=np.int32), np.array([], dtype=np.int32), seq_len=5
    )
    assert_batch_equal(empty_b, (np.zeros((0, 5), dtype=np.int32), np.zeros((0, 5), dtype=np.float32)))

    zero_l = slice_click_history_batch(
        click_vids, user_start, np.array([0, 1], dtype=np.int32), np.array([2, 3], dtype=np.int32), seq_len=0
    )
    assert_batch_equal(zero_l, (np.zeros((2, 0), dtype=np.int32), np.zeros((2, 0), dtype=np.float32)))


@pytest.mark.parametrize("seed, seq_len", [(10, 1), (11, 5), (12, 20), (13, 50)])
def test_end_to_end_build_and_slice_matches_definition(seed, seq_len):
    """端到端闭环检验：先建指针再按 batch 切片，逐样本对照暴力定义。"""
    user_ids, time_ms, is_click = make_sorted_log(
        seed, n=250, num_users=18, click_rate=0.4, time_levels=25, user_stride=2
    )
    rng = np.random.default_rng(seed + 100)
    video_ids = rng.integers(1, 5000, len(user_ids), dtype=np.int32)

    click_u, click_t, user_start_dict, hist_end_idx = build_causal_hist_end_idx(
        user_ids, time_ms, is_click
    )
    click_vids = video_ids[is_click == 1]

    max_uid = int(user_ids.max())
    user_start_arr = np.zeros(max_uid + 1, dtype=np.int32)
    for u, s in user_start_dict.items():
        user_start_arr[int(u)] = int(s)

    # 打乱 batch 顺序，模拟训练时的 DataLoader 随机采样
    perm = rng.permutation(len(user_ids))
    actual = slice_click_history_batch(
        click_vids, user_start_arr, user_ids[perm], hist_end_idx[perm], seq_len=seq_len
    )
    expected_def = slice_batch_by_definition(
        click_vids, user_start_arr, user_ids[perm], hist_end_idx[perm], seq_len=seq_len
    )
    expected_ref = reference_slice(
        click_vids, user_start_arr, user_ids[perm], hist_end_idx[perm], seq_len=seq_len
    )
    assert_batch_equal(actual, expected_def)
    assert_batch_equal(actual, expected_ref)
