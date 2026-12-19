# SpatialNav

从 Hydra Place 图和体素距离场生成房间分区，关联多视角观测，将可回查的证据存入分层记忆，再按目标检索并在图上回放行为树。点云回访登记可单独运行。

## 快速运行

在仓库根目录使用 Python 3.11 或更高版本。以下命令适用于 Linux，安装依赖后可离线运行，默认不调用模型服务。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spatialnav demo
python -m spatialnav.revisit demo
```

第一个命令生成 24 个 Place、两个房间和一条房间邻接边。检查 `status` 为 `supported`，`execution` 和 `closed_edge` 均为 `completed`。它使用合成体素、视图标识和分类分数，默认用 scikit-image 分水岭；执行结果指图上回放。

第二个命令用合成点云和预设描述子测试候选排序与几何配准。检查 `summary.outcomes` 中 `correct_reuse` 和 `created_new` 各为 1。真实描述子提取见下文。

## 分步复现

以下命令在同一个终端依次执行。每次新建工作目录，避免覆盖上一次输出。

```bash
run_dir=$(mktemp -d)
scene="$run_dir/scene"
python -m spatialnav demo --out "$scene"
python -m spatialnav partition "$scene/dsg.json" "$scene/voxels.csv" --floors 0 --out "$run_dir/partition.json"
python -m spatialnav classify "$scene/scores.json" --out "$run_dir/semantic"
cmp "$scene/partition.json" "$run_dir/partition.json"
cmp "$scene/candidates.json" "$run_dir/semantic/candidates.json"
cmp "$scene/views.json" "$run_dir/semantic/views.json"
python -m spatialnav index "$scene" --scene demo --out "$run_dir/index"
python -m spatialnav query "$scene" --scene demo --start 0 --categories hallway office
python -m spatialnav bt "$scene" --scene demo --start 0 --categories hallway office --event closed
```

`cmp` 成功时没有输出。`index` 导出 `graph.json`（空间层次和原图边）、`lexical.json`（记忆记录与词项索引）、`memory.json`（紧凑证据索引）。示例从 Place `0` 查询两个历史观测点，目标依次是 `10` 和 `14`。查询给出的两条路径均从请求起点出发；行为树按访问顺序重新连接各段。查看 `bt.execution.patches` 可确认封路后替换了哪些分支。

```bash
python -m spatialnav query "$scene" --scene demo --start 0 --categories hallway office --cap 1600
python -m spatialnav query "$scene" --scene demo --start 0 --categories office --action confirm
python -m spatialnav bt "$scene" --scene demo --start 0 --categories hallway office --event closed --role 1 --offset 1
```

依次检查 `format=receipt`、`status=unconfirmed`、`bt.execution.reason=no_route`。它们分别表示预算内改用精简凭据、历史记录无法确认当前状态、唯一通道被阻断。任务内改道不修改记忆。

## 接入自己的数据

保持 `--scene` 与观测记录中的 `scene` 一致。用 `demo --out` 生成的目录查看字段和维度。查询所需的四个文件应位于同一目录。

| 文件 | 内容 |
| --- | --- |
| `dsg.json` | 无向 Hydra 图；Place 的 `layer` 为 3，带 `id`、`attributes.position`（米）和 `attributes.distance`；边带 `source`、`target`、`info.weight`。 |
| `partition.json` | `partition` 输出的 `place_to_room` 和 `room_edges`。碎片恢复只影响分组，导航使用原始 Place 边。 |
| `views.json` | 每个房间的观测列表，含所属 `place_id`、`image` 和整数 `timestamp_ns`。 |
| `candidates.json` | 与观测按场景和房间配对的分类、投票与复核信息。 |

**分区。** `voxels.csv` 首行是以米为单位的体素边长，后续每行是 `ix,iy,iz,signed_distance`，不带表头。图和体素共用坐标系，`--floors` 指定各层地面高度。要使用 SuperNav，在 `demo` 或 `partition` 后加 `--supernav DIR`，传入包含 `habitat_area_segmentation.py` 和 `floor_plan.py` 的本地目录。适配器会按 [supernav.py](spatialnav/mapping/supernav.py) 中的 SHA-256 检查版本。

**语义。** `scores.json` 包含 `scene`、类别顺序 `labels` 和 `observations`。每个房间提供 `room_id`、`views` 和形状为视图数 × 类别数的 `scores`。全局中心化均值和逐帧投票一致时直接采纳。冲突时需要 `selections.hov_2` 指定一至两个视图下标，并为 `classify` 传入 `--images DIR --model DIR`。模型目录使用本地 SmolVLM-256M-Instruct，另需 PyTorch、Transformers 和 Pillow。模型对调候选顺序复核，证据不足时保留 `insufficient` 状态。

**记忆与行为树。** `query` 和 `bt` 接受一至两个不同类别；`--action` 支持 `history`、`revisit`、`confirm`。`--identity` 将单目标回访锁定到指定观测。`--limit` 限制每个目标的核验次数，`--verbose` 展示来源与核验过程。默认 `--cap` 按 UTF-8 字节估算；指定 `--tokenizer FILE` 后按 token 估算，需要 `tokenizers` 和与 [delivery.py](spatialnav/memory/delivery.py) 中指纹一致的分词器。`bt` 默认使用本地模板。仅显式指定 `--planner qwen`、分词器和环境变量 `DASHSCOPE_API_KEY` 时才使用在线规划器，发送任务与选出的证据并可能产生费用。

## 点云回访

先准备 `scans.npz`。编码需要 `clouds`（N × P × 3，米）和 `stamp_ns`；回放还需要 `episode`（从 0 开始的非递减批次）、`target_s` 和 `reference_xyz`（N × 3）。时间戳严格递增，参考位置仅用于判定登记结果。编码在安装了 PyTorch、MinkowskiEngine 和 MinkLoc3D 依赖的环境运行，提供本地源码目录，包含 `models/minkloc3d.txt` 和 `weights/minkloc3d_refined.pth`。已有匹配描述子时可直接回放。

```bash
python -m spatialnav.revisit encode "$MINKLOC_DIR" scans.npz descriptors.npz
python -m spatialnav.revisit replay scans.npz descriptors.npz --method descriptor_then_geometry --depth 3 --events
```

`--method` 还支持 `geometry` 和 `descriptor`。编码器检查权重摘要，回放检查批次、时间戳、向量归一化和观测对齐。采集、建图前端、模型权重和真实场景数据由运行者提供。
