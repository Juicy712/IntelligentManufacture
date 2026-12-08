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

正式训练在第 317 轮保存后结束。2026-12-08 完成的评测中，10 回合均收集全部等效废液，用时 950–1,133 步。第 200 轮唯一未稳定入箱的种子 119 在第 317 轮第 984 步达标。后续重点是两处重复接触、更宽来料扰动下的闭环表现，以及 MBSE 的需求、接口与仿真验证关系。[专家演示](results/expert_demo.mp4) · [第 317 轮种子 119 回放](results/epoch317/seed119.mp4)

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

## 从示教重新训练

从组内取得 `demos_100_rgb_concurrent_j4.hdf5` 和 `demos_150_rgb_concurrent_j4_j8.hdf5`，保持原文件名并放在同一个 `outputs/beer_station/v11_dataset/` 目录。150 条版本通过 HDF5 相对链接读取前 100 条。也可以用采集脚本的 `--v11-concurrent` 和 `--from-dataset` 重新生成两批，首批从种子 2000 开始，补采从种子 3000 开始。[采集入口](simulation/collect_v11.py)

```bash
.venv/bin/python -m simulation.train_v11 \
  --dataset outputs/beer_station/v11_dataset/demos_150_rgb_concurrent_j4_j8.hdf5 \
  --output outputs/beer_station/v11_training \
  --profile paper --scope joint --epochs 600 --batch-size 64 --workers 8 --seed 42 --device cuda
```

这条命令使用正式运行的主要参数，从随机权重开始训练。全流程控制为 13 维，旋转用 6D 表示后训练动作为 19 维。RGB 缓存可以用 `--rgb-cache` 加载，经校验的缓存用于加速训练数据读取。[训练入口](simulation/train_v11.py) · [缓存脚本](simulation/cache_v11_rgb.py)
