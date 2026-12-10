# 啤酒次品瓶开盖与废液回收仿真

智能制造理念课程项目。用 robosuite / MuJoCo 模拟已判定为次品的瓶装啤酒从来料到空瓶回收的处理工位。专家脚本采集示教，由 robomimic 读取数据并训练 Diffusion Policy，随后在仿真中进行闭环评测。当前实验使用 **V11 双臂并行版**。

## 工位流程

1. 搬运臂抓取来料瓶，放进中央固定架，固定架夹紧瓶身。
2. 开盖臂对准皇冠盖，下压并提盖，撤离工位时自动卸盖。搬运臂的退让和再次接近与开盖臂部分动作并行。
3. 搬运臂侧夹取瓶，向蓝色废液盒倾倒，再松爪将空瓶放入绿色回收箱。

瓶盖是独立刚体，脱盖和提盖使用接触判据及辅助约束。排液用等效体积模型计算回收量和溢出量。实物脱扣力、液体流动和设备公差尚未标定。[工位实现](simulation/dual_arm_station.py) · [专家脚本](simulation/dual_arm_demo.py)

## 当前进展

- 专家脚本在 12 个来料初态中均完成工序。已采集 150 条双臂 RGB 示教，共 148,198 步，其中 100 条来料 XY 各轴扰动 ±4 mm，50 条扰动 ±8 mm。
- 策略读取一个固定相机、两个腕部相机和双臂本体状态，控制两台 Panda 完成整个工序。`paper` 配置为每路相机使用从头训练的 ResNet-18、GroupNorm 和 SpatialSoftmax，扩散 U-Net 宽度为 `[512, 1024, 2048]`。示教按完整回合划分为 147 条训练、3 条验证。[策略配置](simulation/v11_policy_config.py)

下表为相同的 10 个来料初态（种子 113–122、XY 各轴扰动 ±4 mm、每回合最多 1,500 步）的闭环评测结果。

| 权重 | 送瓶夹紧 | 开盖 | 废液回收 ≥95% | 稳定入箱 | 全工序通过 | 严格成功 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 100 轮 | 10/10 | 10/10 | 8/10 | 6/10 | 6/10 | 0/10 |
| 第 200 轮 | 10/10 | 10/10 | 10/10 | 9/10 | 9/10 | 0/10 |
| 第 317 轮 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 0/10 |

全工序通过检查夹紧、开盖、重新取瓶、废液回收和最终入箱。严格成功要求全过程无评测规则所定义的非预期碰撞，且松爪后在箱内连续稳定 10 个控制步（0.5 秒）。第 317 轮的 10 个回合均记录到搬运臂接触废液盒边缘和自身底座，两对接触也出现在专家对照中。补充分析豁免这两对接触时，第 200 轮成功为 9/10，第 317 轮为 10/10。[评测实现](simulation/eval_v11_joint.py) · [第 317 轮逐回合汇总](results/epoch317/summary.csv) · [接触豁免统计](results/epoch317/expert_exempt.json)

正式训练在第 317 轮保存后结束。2026-12-08 完成的 ±4 mm 评测中，10 回合均收集全部等效废液，用时 950–1,133 步。第 200 轮唯一未稳定入箱的种子 119 在第 317 轮第 984 步达标。[专家演示](results/expert_demo.mp4) · [第 317 轮种子 119 回放](results/epoch317/seed119.mp4)

### 分布外扰动与异常工况摸底（第 317 轮）

为明确纯视觉 DP（System 1）的能力边界，在空闲 GPU 上使用与训练一致的 EGL 渲染，对第 317 轮权重补充了空间分布外偏移与过程异常注入摸底（每回合上限 1,500 步；全工序通过同样要求夹紧、开盖、取瓶、≥95% 废液回收与稳定入箱）：

| 测试工况 | 场景说明 | 全工序通过 | 稳定入箱 | 典型表现 |
| --- | --- | ---: | ---: | --- |
| `±12 mm` 随机偏移 | 1.5 倍最大训练扰动（种子 113–115） | 3/3 | 3/3 | 961–1,284 步完成全工序 |
| `±16 mm` 随机偏移 | 2 倍最大训练扰动（种子 113–115） | 3/3 | 3/3 | 995–1,117 步完成全工序 |
| `+18/+18 mm` 角点 | 固定极限正角点来料（种子 113） | 0/1 | 0/1 | 来料处空抓闭合后悬停超时 |
| `-18/-18 mm` 角点 | 固定极限负角点来料（种子 113） | 0/1 | 0/1 | 偏抓后在夹具外半空悬停超时 |
| `infeed_bump` | 抓前第 15 步来料突发滑移 `+15/+12 mm` | 1/2 | 1/2 | 净偏移较小回合追抓成功，大偏移回合漏抓超时 |
| `sticky_cap` | 首次 5 mm 脱扣动作触发拦截 1 次 | 2/2 | 2/2 | 在瓶盖上方短暂停顿后继续上提完成（未退回重来） |
| `no_cap` | 无盖来料次品瓶（初始已无盖） | 0/2 | 0/2 | 装入固定架后开盖臂悬停在空瓶口，双臂死锁至超时 |
| `drain_stall` | 首次倾倒至 45% 堵流，回正后清障 | 0/1 | 1/1 | 无法感知瓶内残液，直接将剩余 55% 酒液的瓶投入绿箱 |

第 317 轮纯视觉 DP 在本批 ±16 mm 扰动样本中完成闭环。±18 mm 角点、无盖来料与不可见的残液故障用于验证故障恢复。[摸底评测入口](simulation/probe_v11_stress.py)

### 纯 DP 与 Hybrid v1 对照

两组使用相同的第 317 轮权重、16 个配对初态和每回合 1,500 步的上限。Hybrid 先执行视觉 DP，检测到工序停滞或排液不足等情况时，由同济平台的 DeepSeek-V4.1-Flash 选择恢复原语。2026-12-09 完成 8 种工况、32 个回合的 CUDA/EGL 仿真评测。

| 工况 | 纯 DP 全工序通过 | Hybrid 全工序通过 |
| --- | ---: | ---: |
| 标称 ±4 mm | 3/3 | 3/3 |
| 随机偏移 ±16 mm | 3/3 | 3/3 |
| ±18 mm 正、负角点 | 0/2 | 2/2 |
| 来料滑移 | 1/2 | 1/2 |
| 无瓶盖 | 0/2 | 2/2 |
| 排液堵流 | 0/2 | 2/2 |
| 开盖重压 | 0/2 | 2/2 |
| 合计 | 7/16 | 15/16 |

逐对比较，9 对从失败转为通过，1 对从通过转为失败。纯 DP 堵流时只回收 45% 的废液，Hybrid 两次都补倒至 100% 后入箱。标称下 Hybrid 未触发接管，步数与纯 DP 一致。整轮发出 41 次 API 请求，累计等待 84.2 秒，使用 72,712 Token。[逐回合 CSV](results/hybrid_1796811190078210601/comparison_summary.csv) · [评测 JSON](results/hybrid_1796811190078210601/comparison_summary.json) · [堵流恢复回放](results/hybrid_1796811190078210601/drain_stall/hybrid_dp_system2/seed113.mp4)

两组严格成功均为 0/16。按前述两对接触豁免规则，同时完成全工序且无额外接触的回合为纯 DP 7/16、Hybrid 5/16。Hybrid 的 11 个接管回合均在入箱时记录到夹爪接触绿箱左壁。滑移种子 113 在瓶身仍倾斜时接管，三次入箱对准失败。[滑移接管回放](results/hybrid_1796811190078210601/infeed_bump/hybrid_dp_system2/seed113.mp4)

## 安装与演示

在 Linux 上使用 Python 3.12，在项目根目录执行以下命令。建议使用独立虚拟环境。

```bash
git clone --depth 1 --branch v0.5.0 https://github.com/ARISE-Initiative/robomimic.git third_party/robomimic
git -C third_party/robomimic apply ../../simulation/robomimic.patch
python3.12 -m venv .venv
CMAKE_POLICY_VERSION_MINIMUM=3.5 .venv/bin/python -m pip install -r simulation/requirements.txt

OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simulation.dual_arm_demo --v11-concurrent
```

标称来料下，专家脚本约 986 步完成工序，输出 JSON 中的 `success` 应为 `true`，`collected` 应为 `1.0`。此命令无需下载权重和数据。若需要录像，配置 MuJoCo 离屏渲染后追加 `--video outputs/demo.mp4`。

## 复跑策略评测

从组内取得第 317 轮权重 `model_epoch_317.pth`，放到 `outputs/checkpoints/`。正式评测使用 CUDA 推理和 OSMesa 离屏渲染。使用下面的命令前，请安装能被系统加载的 OSMesa 库。有可用 EGL 的机器可将命令中的 `MUJOCO_GL=osmesa` 改为 `MUJOCO_GL=egl`。CPU 推理可将 `--device cuda` 改成 `--device cpu`。

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=osmesa .venv/bin/python -m simulation.eval_v11_joint \
  --checkpoint outputs/checkpoints/model_epoch_317.pth \
  --output outputs/eval_epoch317/result.json --video-dir outputs/eval_epoch317 \
  --episodes 10 --seed 113 --jitter 0.004 --horizon 1500 --device cuda
```

再次运行时使用新的输出目录。评测逐回合写入 JSON，`completed` 为 `true` 表示指定回合已全部完成。去掉 `--video-dir` 可跳过录像，策略仍需要离屏渲染来获取相机观测。

摸底入口支持 `--offset-xy` 指定固定偏移，以及用 `--suite` 批量运行工况。以下命令单独复跑无盖场景。

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -m simulation.probe_v11_stress \
  --checkpoint outputs/checkpoints/model_epoch_317.pth \
  --scenario no_cap --episodes 2 --seed 113 --jitter 0.004 --horizon 1500 \
  --output outputs/probe/no_cap.json --video outputs/probe/no_cap_seed113.mp4 --device cuda
```

### 复跑纯 DP 与 Hybrid v1 对照

确保第 317 轮权重位于 `outputs/checkpoints/model_epoch_317.pth`，并在同一 Python 环境安装 `httpx==0.27.0`。将 [密钥模板](tongji.example.toml) 复制为项目根目录的 `tongji.local.toml`，填入 [同济平台](https://agi.tongji.edu.cn/models/hub/125) 签发的 API Key。该本地文件已加入 Git 忽略规则。

在 VS Code 打开项目根目录，从命令面板选 **运行任务（Tasks: Run Task）**，再选 **运行第 2 项和第 4 项对照评测**。也可在项目根目录运行以下命令。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simulation.agentic.runner
```

评测按 [工况套件](simulation/agentic/hybrid_benchmark.json) 配对运行，逐回合写入 `results/hybrid_<时间戳>/`。可用 `--case drain_stall` 单独评测堵流，或用 `--mode dp_only` 单独复跑纯 DP 基线。

### 运行 Robot-Use Hybrid v2

v2 从第 0 步向同济 DeepSeek-V4.1-Flash 提供工位、开盖头和搬运腕部的三视角拼图，以及 17 维双臂本体观测。模型每轮选择一项操作，可分段运行第 317 轮 DP、调用恢复原语或结束回合。请求保留最近两张拼图。底层原语使用仿真几何做闭环对位，全工序和碰撞指标由仿真评测器计算。

沿用 `tongji.local.toml` 与第 317 轮权重。在 VS Code 命令面板选择 **运行任务** → **运行 Robot-Use Hybrid v2 对照评测（20 对）**，或在项目根目录启动。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simulation.agentic_v2.runner
```

新版套件按标称 ±4 mm、±18 mm 外圈、无盖和开盖重压四类工况各跑五个配对初态。所有回合逐局落盘，Hybrid 另存每轮的图像与决策记录。默认目录为 `results/robot_use_hybrid_<时间戳>/`。可追加 `--per-case 1 --mode robot_use_hybrid` 抽查四个代表回合。[新版入口](simulation/agentic_v2/runner.py) · [20 个配对初态](simulation/agentic_v2/hybrid_benchmark.json)

### 运行 Robot-Use Hybrid v3（当前版：`14/20`）

v3 给模型工位、正俯视、开盖近景、搬运腕部四路纯原图 RGB，以及 17 维本体观测（不依赖相机标定与仿真真值）。模型可让第 317 轮视觉 DP 连续自主执行全流程，系统仅在双臂纯本体运动静止或原地悬停时自动停顿交回模型接管；模型通过单臂绝对位姿或相对路点纠错，完成后再交还 DP 或手动收尾。[v3 入口](simulation/agentic_v3/runner.py) · [四视角样图](results/robot_use_v3_observation.jpg)

沿用 `tongji.local.toml`、第 317 轮权重与 `horizon=2500`、`max-agent-turns=1000`。在 VS Code 选择 **运行任务** → **运行 Robot-Use Hybrid v3（20 局）**，或在项目根目录启动：

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m simulation.agentic_v3.runner
```

默认每局最多 2,500 步、1,000 轮模型调用，结果写到 `results/robot_use_v3_<时间戳>/`。追加 `--per-case 1` 可抽查四局，追加 `--case ood_edge_18mm --seed 115` 可单独复评该初态。汇总自动并列同初态的 1,500 步纯 DP 历史成绩（全工序 5/20）。

2026-12-10 完成 Robot-Use Hybrid v2.1 与 v3.1（纯 RGB 零标定）正式 20 局对照评测，初始瓶位逐局与历史纯 DP 一致：

| 工况 | 纯 DP（1,500 步） | v2.1 固定原语（1,500 步） | v3.1 自由路点（2,500 步） | v3.1 零额外碰撞通过 |
| --- | ---: | ---: | ---: | ---: |
| 标称 ±4 mm (`nominal_j4`) | 5/5 | 5/5 | 5/5 | 5/5 |
| ±18 mm 外圈 (`ood_edge_18mm`) | 0/5 | 0/5 | 0/5 | 0/5 |
| 无盖 (`no_cap`) | 0/5 | 4/5 | 4/5 | 4/5 |
| 开盖重压 (`sticky_cap_cycle`) | 0/5 | 0/5 | 5/5 | 5/5 |
| 合计 | 5/20 | 9/20 | 14/20 | 14/20 |

v3.1 在非外圈三组达到 `14/15` 全工序通过且全程零非豁免碰撞；`ood_edge_18mm` 受限于无标定纯 RGB 对 `4 mm` 卡槽的盲抓落位精度尚未突破。[v2.1 逐局 CSV](results/robot_use_hybrid_1796828109609681147/comparison_summary.csv) · [v3.1 逐局 CSV](results/robot_use_v3_1_formal/comparison_summary.csv) · [v3.1 完整 JSON](results/robot_use_v3_1_formal/comparison_summary.json)

## 从示教重新训练

从组内取得 `demos_100_rgb_concurrent_j4.hdf5` 和 `demos_150_rgb_concurrent_j4_j8.hdf5`，保持原文件名并放在同一个 `outputs/beer_station/v11_dataset/` 目录。150 条版本通过 HDF5 相对链接读取前 100 条。也可以用采集脚本的 `--v11-concurrent` 和 `--from-dataset` 重新生成两批，首批从种子 2000 开始，补采从种子 3000 开始。[采集入口](simulation/collect_v11.py)

```bash
.venv/bin/python -m simulation.train_v11 \
  --dataset outputs/beer_station/v11_dataset/demos_150_rgb_concurrent_j4_j8.hdf5 \
  --output outputs/beer_station/v11_training \
  --profile paper --scope joint --epochs 600 --batch-size 64 --workers 8 --seed 42 --device cuda
```

这条命令使用正式运行的主要参数，从随机权重开始训练。全流程控制为 13 维，旋转用 6D 表示后训练动作为 19 维。RGB 缓存可以用 `--rgb-cache` 加载，经校验的缓存用于加速训练数据读取。[训练入口](simulation/train_v11.py) · [缓存脚本](simulation/cache_v11_rgb.py)
