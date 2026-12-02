# 严格因果的历史点击流与批量切片

建议用时：15 分钟

## 要实现什么

在 `causal_history.py` 中用 numpy 实现两个配套函数，完成序列推荐中“按指针存储历史 + 批内向量化切片”的完整闭环：

1. `build_causal_hist_end_idx(user_ids, time_ms, is_click)`
2. `slice_click_history_batch(click_video_ids, user_start, batch_user_ids, batch_hist_end_idx, seq_len)`

在序列推荐的离线训练中，如果为每条曝光样本单独拷贝一份定长历史点击序列，内存和磁盘会随序列长度成倍膨胀。常见做法是只保存一份按 `(user_id, time_ms)` 排列的全局扁平点击流，离线为每个用户记录起始下标、为每条曝光记录严格因果右边界指针，训练取 batch 时再按指针向量化切出最近 `seq_len` 条历史点击。

### 1. `build_causal_hist_end_idx(user_ids, time_ms, is_click)`

输入 `(user_ids, time_ms, is_click)` 是**已经按 `(user_id, time_ms)` 升序排好**的曝光日志。函数需要完成两件事：

1. 提取所有 `is_click == 1` 的记录，保持原有顺序，形成全局扁平点击流 `(click_user_ids, click_time_ms)`。
2. 记录每个在 `user_ids` 中出现过的用户在扁平点击流中的起始下标 `user_click_start[u]`，并为每条曝光样本 `i`（属于用户 `u`、时间戳为 `t = time_ms[i]`）计算右边界指针 `hist_end_idx[i]`，使得左闭右开切片

   ```python
   click_time_ms[user_click_start[u] : hist_end_idx[i]]
   ```

   **恰好包含用户 `u` 所有满足 `click_time < t`（严格小于）的历史点击**。

要求严格小于（而非小于等于）有两个原因：
- 当曝光样本本身发生了点击时，避免把当前样本自己放进自己的历史序列（标签穿越）；
- 同一次刷屏请求可能在同一毫秒返回多条曝光，严格小于避免同批次曝光之间互相泄露。

时间复杂度必须是 `O(N log N)`：不能逐样本扫点击表（`O(N²)`），也不能对每个用户做全表布尔掩码（`O(U · N)`，用户数上万时会超时）。测试里有一条 80 万样本、3 万用户的用例，限时 4 秒。

### 2. `slice_click_history_batch(click_video_ids, user_start, batch_user_ids, batch_hist_end_idx, seq_len)`

根据扁平点击流与样本右边界指针，为一个 batch 批量切出最近 `seq_len` 条历史点击视频 ID 及有效位掩码。

约定：
- 每个样本可用的历史点击区间是 `[user_start[u], hist_end_idx)`，可用条数为 `avail = max(end - start, 0)`。
- 实际截取条数为 `length = min(avail, seq_len)`。
- 若可用条数超过 `seq_len`，必须截取**最近**的 `seq_len` 条，即 `[end - length : end]`（保持点击流中的时间先后顺序）。
- 若不足 `seq_len`，真实点击左对齐放在前 `length` 位，**右侧**以 `0`（`<PAD>`）补齐。
- `hist_mask` 中真实点击位为 `1.0`，补齐位为 `0.0`。

应尽量用向量化数组操作完成，避免逐样本 Python 循环切片。

## 接口

### `build_causal_hist_end_idx`

| 参数 | 含义 |
| --- | --- |
| `user_ids` | 形状 `(N,)` 的一维整数数组，已按 `(user_id, time_ms)` 升序排列 |
| `time_ms` | 形状 `(N,)` 的一维整数数组，曝光时间戳（同一用户内升序，允许同毫秒重复） |
| `is_click` | 形状 `(N,)` 的一维数组，取值 `0` 或 `1`（`1` 表示点击） |

返回四元组 `(click_user_ids, click_time_ms, user_click_start, hist_end_idx)`：

| 返回值 | 含义 |
| --- | --- |
| `click_user_ids` | 形状 `(M,)` 的一维数组，扁平点击流对应的用户 ID |
| `click_time_ms` | 形状 `(M,)` 的一维数组，扁平点击流对应的时间戳 |
| `user_click_start` | `dict[int, int]`，日志中每个出现过的 `user_id` 在点击流中的起始下标；从未点击过的用户记为 `0` |
| `hist_end_idx` | 形状 `(N,)` 的 `int32` 一维数组，每条曝光样本在点击流中的右边界（左闭右开）；从未点击过的用户所有样本均为 `0` |

### `slice_click_history_batch`

| 参数 | 含义 |
| --- | --- |
| `click_video_ids` | 形状 `(M,)` 的 `int32` 一维数组，扁平点击流中的编码视频 ID（不含 `0`，`0` 保留给 `<PAD>`） |
| `user_start` | 形状 `(max_uid + 1,)` 的 `int32` 稠密查表数组，`user_start[u]` 为用户 `u` 在点击流中的起始下标 |
| `batch_user_ids` | 形状 `(B,)` 的 `int32` 一维数组，当前 batch 的用户 ID |
| `batch_hist_end_idx` | 形状 `(B,)` 的 `int32` 一维数组，当前 batch 每条样本的右边界指针 |
| `seq_len` | 整数，需要截取的最大历史序列长度（如 20 / 50 / 100） |

返回二元组 `(hist_vid, hist_mask)`：

| 返回值 | 含义 |
| --- | --- |
| `hist_vid` | 形状 `(B, seq_len)` 的 `int32` 数组，最近历史点击视频 ID，右侧补 `0` |
| `hist_mask` | 形状 `(B, seq_len)` 的 `float32` 数组，真实点击位为 `1.0`，补齐位为 `0.0` |

## 必须正确处理的情况

- 同一毫秒存在多条曝光（其中部分或全部发生点击）：同毫秒内的点击不能互相可见；点击样本不能包含自己。
- 从未点击过的冷启动用户：`user_click_start[u] == 0`，`hist_end_idx == 0`，切片后 `hist_vid` 与 `hist_mask` 均为全 `0`。
- 历史长度超过 `seq_len`、恰好等于 `seq_len`、小于 `seq_len` 以及等于 `0`（包括 `end < start` 的防御处理）。
- 样本历史位于点击流末尾附近时，补齐位不能索引越界，也不能混入 `click_video_ids[0]` 或其他用户的点击。
- 没有任何点击（`M == 0`）、空输入（`N == 0` 或 `B == 0`）以及 `seq_len == 0`。
- 不同用户的 `user_id` 不连续且时间戳区间互相重叠，不同用户的点击不能串扰。

## 不要求

- 对输入重新排序（可假定输入已按 `(user_id, time_ms)` 升序排列）
- 附带 `author_id`、`primary_tag` 等多列侧信息的同步编码映射
- 左补齐（只要求右侧补 `0`）

## 检验方式

- 手算小用例，覆盖点击自身、同毫秒多曝光、冷启动用户、超长最近截断、流末尾防越界与补齐位清零。
- 与按定义逐样本扫描、逐样本切片的暴力实现逐条对比，并测试两个函数串联后的端到端一致性。
- 大规模用例在子进程中运行，检查耗时和内存。
- 与参考实现对比。
