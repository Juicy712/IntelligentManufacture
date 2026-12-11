# 啤酒次品瓶开盖与废液回收仿真

智能制造理念课程项目。用 robosuite / MuJoCo 模拟次品瓶的来料、开盖、排液与空瓶回收。当前演示采用两台 Franka Panda 并行作业，一台搬运瓶子，另一台使用 V11 专用开盖头。专家脚本生成示教，由 robomimic 训练视觉 Diffusion Policy，再在仿真中闭环评测。

[小组实验交接](HANDOVER.md) 汇总工位 SOP、训练配置、逐工况结果、成功判据和待验证项。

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

从组内取得第 317 轮权重 `model_epoch_317.pth`，放到 `outputs/checkpoints/`。标称策略评测使用 CUDA 推理和 OSMesa 离屏渲染。使用下面的命令前，请安装能被系统加载的 OSMesa 库。有可用 EGL 的机器可将命令中的 `MUJOCO_GL=osmesa` 改为 `MUJOCO_GL=egl`。CPU 推理可将 `--device cuda` 改成 `--device cpu`。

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

v2 套件按标称 ±4 mm、±18 mm 外圈、无盖和开盖重压四类工况各跑五个配对初态。所有回合逐局落盘，Hybrid 另存每轮的图像与决策记录。默认目录为 `results/robot_use_hybrid_<时间戳>/`。可追加 `--per-case 1 --mode robot_use_hybrid` 抽查四个代表回合。[新版入口](simulation/agentic_v2/runner.py) · [20 个配对初态](simulation/agentic_v2/hybrid_benchmark.json)

### 运行 Robot-Use Hybrid v3.1

沿用 `tongji.local.toml` 和第 317 轮权重。在 VS Code 选择 **运行任务** → **运行 Robot-Use Hybrid v3（20 局）**，或在项目根目录启动。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m simulation.agentic_v3.runner
```

默认每局最多 2,500 步、1,000 轮模型调用，结果写到 `results/robot_use_v3_<时间戳>/`。追加 `--per-case 1` 抽查四个工况，或追加 `--case ood_edge_18mm --seed 115` 单独复评指定初态。汇总可并列同初态的历史纯 DP 成绩，默认历史上限为 1,500 步。新版评测器在全工序达标且持续稳定入箱 10 步后以 `process_complete` 停机。[运行入口](simulation/agentic_v3/runner.py)

使用下列命令对纯 DP 和 Hybrid 使用相同的 2,500 步上限进行 40 对评测。每类工况各 10 对。CSV 和 JSON 逐局更新，默认保留视频与 Hybrid 观测图。只复跑纯 DP 可把 `--mode both` 改为 `--mode dp_only`。[配对工况配置](simulation/agentic_v3/overnight_benchmark.json)

```bash
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python -u -m simulation.agentic_v3.runner \
  --device cuda --mode both --suite simulation/agentic_v3/overnight_benchmark.json
```

## 从示教重新训练

从组内取得 `demos_100_rgb_concurrent_j4.hdf5` 和 `demos_150_rgb_concurrent_j4_j8.hdf5`，保持原文件名并放在同一个 `outputs/beer_station/v11_dataset/` 目录。150 条版本通过 HDF5 相对链接读取前 100 条。也可以用采集脚本的 `--v11-concurrent` 和 `--from-dataset` 重新生成两批，首批从种子 2000 开始，补采从种子 3000 开始。[采集入口](simulation/collect_v11.py)

```bash
.venv/bin/python -m simulation.train_v11 \
  --dataset outputs/beer_station/v11_dataset/demos_150_rgb_concurrent_j4_j8.hdf5 \
  --output outputs/beer_station/v11_training \
  --profile paper --scope joint --epochs 600 --batch-size 64 --workers 8 --seed 42 --device cuda
```

这条命令使用正式运行的主要参数，从随机权重开始训练。报告结果可用组内的第 317 轮归档权重直接复评。RGB 缓存可以用 `--rgb-cache` 加载，经校验的缓存用于加速训练数据读取。[训练入口](simulation/train_v11.py) · [缓存脚本](simulation/cache_v11_rgb.py)
