# scRIVE 中文教程：从细胞后验概率到可复核的审阅队列

假设你有一批已经映射到参考图谱的细胞。分析人员已经按供者划好了待审阅的组，但本周只能看其中的五分之一。scRIVE 回答的是**先看哪些组**。它不从表达矩阵学习嵌入，不替你聚类，也不把排在第一位解释为“最罕见”或“注释最可信”。

本例不需要下载图谱。[cells.csv](../examples/cells.csv) 的 21 个细胞、3 名供者和所有概率都是手工构造的；T、B、myeloid 只是演示用的参考列名。例子用来核对接口、顺序和证书，不能作为生物学验证。

要复算论文而不是运行教学示例，请打开[投稿版复现指南](../reproducibility/article/README.md)。其中的 S3b 代码分别计算原预设群体预算和事后跳过不足五细胞群体的结果。投稿版工作簿包含 S4 的心脏分母说明和 S5 的模拟条件说明；公开 v1.1.0 附件只提供冻结输入，不应拿旧版表注代替投稿版。

## 1. 安装并确认使用的是哪个版本

在本仓库根目录打开终端，先建隔离环境：

```sh
python -m venv .venv
```

Linux/macOS 用 `source .venv/bin/activate`，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`。然后执行：

```sh
python -m pip install .
python -c "import scrive; from importlib.metadata import version; print(scrive.__version__, version('scrive-review'))"
```

应显示 `1.1.0 1.1.0`。这是软件发行版本；下文 JSON 里的 `schema_version: "1.0"` 是输出格式版本，两者用途不同。以下命令仍从仓库根目录执行；示例脚本随源码提供，安装后的排队程序本身无需依赖此目录。

## 2. 先对齐细胞，再汇总成组

真实项目通常有三份上游信息：每个细胞的供者、每个细胞的组成员关系，以及参考模型输出的类别后验概率。

1. 先固定参考模型、类别名称及列顺序，再导出逐细胞概率。不同批次如果列顺序不同，要按类别名称重排；某批次缺失一类并不等于它的概率为零。不要把 UMAP 坐标、原始计数、logits、硬标签或一列最大置信度当作后验矩阵。
2. 用唯一的 `cell_id` 显式连接三份表，并检查两边键集合和一对一关系。条码跨样本复用时先加样本前缀。检查未匹配、重复及质控后剔除的细胞，记录原因；不要让一次内连接悄悄改变组大小。
3. 一个审阅组只能属于一名供者。若不同供者都用局部标签 `G1`，先构造无冲突、可追溯的全局组 ID，如 `D1:G1` 与 `D2:G1`。若同一组本来就混合供者，应回到分组环节界定审阅单位，不要拿多数供者代替。保存原始成员表，方便审阅时找回细胞。
4. 导出与示例同结构的 UTF-8 CSV：`cell_id,group_id,donor_id` 加上按固定顺序排列的 `p_<类别>` 列。用于盲评时，组的构造、过滤与输入都不能使用待评价的查询真值标签。供者 ID 可以是稳定的匿名代号，不要发布个人识别信息。

以 `D3:G4` 为例，两行后验分别是 `(0.46, 0.14, 0.40)` 和 `(0.50, 0.10, 0.40)`。每个细胞等权，平均得到组向量 `(0.48, 0.12, 0.40)`，组大小为 2。这是本教程明确选择的汇总规则，不是 scRIVE 内置的聚类或校准步骤。混杂的组平均后可能看起来与一个真实的中间状态相似，证书无法区分两者。

## 3. 生成 NPZ，检查形状

```sh
python examples/prepare_npz.py examples/cells.csv run/groups.npz
```

会得到 `21 cells -> 10 groups x 3 classes`。转换脚本拒绝重复细胞、跨供者组、负值、非有限概率，以及行和明显不为 1 的细胞后验。通过检查后先将每行归一化，再求组平均。已经有组级表时无需展开到细胞：按同一个组 ID 索引取出以下四个数组，写入同一个 NPZ 即可。

| 键 | 本例形状 | 约束 |
| --- | --- | --- |
| `probabilities` | (10, 3) | 行是组，列是参考类；有限、非负，每行总量大于 0。核心会逐行归一化。 |
| `group_sizes` | (10,) | 一维正数，本例为成员细胞数，总和 21。不是成本权重。 |
| `group_ids` | (10,) | 一维 Unicode 字符串，全局唯一且非空。不要存成 object 数组。 |
| `donor_ids` | (10,) | 一维 Unicode 字符串，非空，可重复，与同一行的组严格对应。 |

本例额外保存 `class_names`（T、B、myeloid），供人核对，不参与排队。可用 `np.savez_compressed` 写入；请显式用 `dtype=str` 产生 ID 数组。不要为读取 object 数组而开启 pickle。如果来自 AnnData，应按同一份 `obs_names` 对齐 `obs` 元数据和预测矩阵；供者、成员关系或类别列顺序变更后，要生成新的输入版本。

## 4. 在 Python 中取队列前 20%

以下代码可以直接运行（先完成第 3 步）：

```python
import numpy as np
from scrive import build_scrive_order

with np.load("run/groups.npz", allow_pickle=False) as z:
    p, sizes = z["probabilities"], z["group_sizes"]
    ids, donors = z["group_ids"].tolist(), z["donor_ids"].tolist()
    assert z["class_names"].tolist() == ["T", "B", "myeloid"]
    assert p.shape == (10, 3) and sizes.sum() == 21
plan = build_scrive_order(p, sizes, ids, donors)
c = plan.certificate
assert sorted(plan.order_indices) == list(range(len(ids)))
assert tuple(ids[i] for i in plan.order_indices) == c.ordered_group_ids
assert c.all_groups_emitted_once and c.objective_monotone and c.greedy_marginals_nonincreasing
budget = (len(ids) + 4) // 5
lookup = dict(zip(ids, zip(donors, sizes)))
for rank, gid in enumerate(c.ordered_group_ids[:budget], 1):
    print(rank, gid, *lookup[gid])
```

应依次显示 `1 D3:G4 D3 2`、`2 D2:G1 D2 2`。这是 10 组中的 2 组，恰好涉及 21 个细胞中的 4 个，并不是按细胞抽取 20%。这里约定组数向上取整：11 组取 3 组，1 组取 1 组。若合同要求**绝不超过** 20%，应向下取整（不足 5 组可能一个也不能取）。若时间成本差异很大，要单独建模；此处不保证时长最优。预算增加时只延长同一份队列，不需要重新算。

## 5. 用 CLI 固化输出，再用 Python 复核

```sh
scrive-order run/groups.npz run/queue.json
python examples/review.py run/groups.npz --check run/queue.json
```

找不到命令时，在同一环境中用 `python -m scrive.cli run/groups.npz run/queue.json` 替代第一行。CLI 和 NPZ 转换脚本都拒绝覆盖已有文件；复核已有结果只运行第二行。换输入应使用新的运行目录。Python 返回的计划与证书是冻结的数据类，序列是元组；磁盘上的 JSON 仍是普通文件，不是不可修改的存储。

如何读证书：

- `ordered_group_ids` 是稳定的交接键。索引从 0 开始，只适用于输入当时的行顺序。元数据即使重排，也应按组 ID 连接。若将**四个数组一起**倒序，索引会变，组顺序及两个证书哈希不应变；只倒序其中一个数组是错配。
- `objective_values` 是每个前缀的累计目标，`marginal_gains` 是每步增量；不是概率、置信区间或效应量。三项布尔检查分别表示每组恰好出现一次、目标在容差内不下降、边际收益在容差内不增加。不能只看到三个 true 就认定文件和输入匹配。
- `input_sha256` 对按组 ID 排序后的规范化输入及若干固定参数计算；`sequence_sha256` 对完整的有序组 ID 数组计算。同一队列不代表同一输入。例如改动组大小可能不改变顺序，但会改变输入摘要。类别名称、模型版本和细胞成员明细不在这两个哈希里。
- `--check` 根据 NPZ 重算计划，检查索引与 ID 一一对应，独立重算队列摘要，再逐字段比对已保存的 JSON。建议在相同软件和数值依赖环境中做严格重放；最后几位浮点差异也可能使严格比对失败。哈希不是签名，也不证明输入来自可信来源。

本例的两个证书摘要（仅适用于未改动的示例）：

| 字段 | SHA256 |
| --- | --- |
| `input_sha256` | `5a2bac290d7d382386ae227db2f63c83b4867bb25e5525de51773d7eecf76a9c` |
| `sequence_sha256` | `5652945c04e2fc5e2fcfd29c9190d86a43894f70ad74119c98ab47047bd14db9` |

归档时另存原始 CSV、NPZ、JSON、成员表、类名顺序、映射模型版本、依赖版本和实际预算。在独立只读位置保存文件级 SHA256；例如 PowerShell 用 `Get-FileHash -Algorithm SHA256 run/groups.npz,run/queue.json`。文件摘要检验字节是否改变，证书摘要检验规范化输入或组顺序，不要混用。

## 6. 哪些结论不能从队列得到

固定目标由三部分组成：0.50 表示组间相似性的覆盖，0.30 表示全局参考类的覆盖，0.20 表示按供者分层的参考类覆盖。它们与示例的 **20% 审阅预算无关**。最多保留 32 个近邻（本例只有 10 组）；稀有度指数为 0，最终各类等权，组大小参与类质量记录但不是按细胞数多寡排队。收益并列时按规范组 ID 处理，因此不要用临时行号充当稳定 ID。

贪心前缀的近似保证针对这个固定的覆盖目标，不是对真实稀有状态召回、诊断准确率或每名供者都被选中的保证。参考遗漏、后验失准、分组混杂或查询数据偏移都可能让早期审阅集中在错误方向。优先级是人工复核的起点，应回到成员细胞、原始证据及独立标注判断。本软件示例不复现论文效果量；真实口腔数据的四个折次重放由独立的配套图表包提供，无需复制到本仓库。
