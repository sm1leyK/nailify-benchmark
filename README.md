# Nailify Benchmark v1.1-dev

深圳大学最优化方法课程小组项目。给定一张源图，我们只移动预处理后的像素，让结果尽量接近目标。静态任务拟合一张图，动态任务用同一批像素连续拟合多个目标帧，并考察跨帧运动。每个源像素在每一帧中必须恰好出现一次，颜色保持原样。

三位组员独立分析问题、建立数学模型、设计内部目标函数和实现算法。共享仓库规定输入输出、约束、开发数据、外部指标和候选预算。建议把自己的算法放在独立目录或个人仓库，在本地通过包装器接入，无需改公共评测器或向共享仓库提交个人算法。

## 安装和快速开始

### Windows PowerShell

直接调用虚拟环境里的 Python，无需运行 PowerShell 激活脚本。

```powershell
git clone https://github.com/sm1leyK/nailify-benchmark.git
cd nailify-benchmark
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m benchmark --suite quick --algorithm stationary --output-dir results/quick
.\.venv\Scripts\python.exe -m benchmark --suite development --algorithm stationary --assets-manifest data/development/assets_manifest.json --output-dir results/development
.\.venv\Scripts\python.exe -m unittest discover -s benchmark/tests -v
```

### Windows CMD

```bat
git clone https://github.com/sm1leyK/nailify-benchmark.git
cd nailify-benchmark
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m benchmark --suite quick --algorithm stationary --output-dir results/quick
.venv\Scripts\python.exe -m benchmark --suite development --algorithm stationary --assets-manifest data/development/assets_manifest.json --output-dir results/development
.venv\Scripts\python.exe -m unittest discover -s benchmark/tests -v
```

### macOS / Linux

```sh
git clone https://github.com/sm1leyK/nailify-benchmark.git
cd nailify-benchmark
python3 -m venv .venv --prompt nailify
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m benchmark --suite quick --algorithm stationary --output-dir results/quick
python -m benchmark --suite development --algorithm stationary --assets-manifest data/development/assets_manifest.json --output-dir results/development
python -m unittest discover -s benchmark/tests -v
```

安装较慢时，可在对应终端的安装命令末尾加上 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，保留 TLS 校验。

跨平台验证以 [Benchmark compatibility 工作流](https://github.com/sm1leyK/nailify-benchmark/actions/workflows/benchmark.yml) 对应提交的实际结果为准。矩阵为 Windows、Ubuntu、macOS，各用 Python 3.12 和 3.14。另在 Apple M4、macOS 26.0.1 arm64、Python 3.14.0 上本地运行回归及冒烟测试。

Quick 的 6 项均为可运行的合成实例，属于 Development。Development 有 24 个合成实例和 12 个真实素材实例，其中静态、动态各 6 个。素材随仓库分发，运行带有 `--assets-manifest` 的开发命令即可使用。评测负责人须在正式评测前生成未公开的独立测试实例，因为之前的候选参数已出现在个人仓库的公开历史中。正式测试集和压力测试集由评测负责人另行管理。

## 跑参考算法或接入自己的算法

以下示例的 `-m benchmark` 及其参数三个平台通用。PowerShell 将开头的 `python` 换为 `.\.venv\Scripts\python.exe`，CMD 换为 `.venv\Scripts\python.exe`，macOS/Linux 用已激活环境中的 `python`。Windows 复制多行示例时可合成一行并去掉行尾的 `\`。


```sh
python -m benchmark --case development-shuffle-01 --algorithm exact --output-dir results/exact --render
python -m benchmark --case development-translation-00 --algorithm obamify-style --output-dir results/swaps --render
python -m benchmark --case development-translation-00 --algorithm sequential-exact --output-dir results/sequential --render
python -m benchmark --case development-translation-00 --algorithm solution:solve --output-dir results/custom --render
```

| 参考方法 | 用途与局限 |
| --- | --- |
| Stationary | 原图不动，用来判断运动指标的下限和静止时的图像质量 |
| Exact | 精确求解静态 Obamify 参考目标。独立逐帧 Exact 不保证动态全局最优，稠密矩阵可能超出预算 |
| Obamify-style | 从原图位置出发做随机交换，只接受改善参考目标的交换。随机近似，无全局最优保证 |
| Sequential Exact | 首帧从原图出发，随后沿用上一帧位置作为移动起点。仅保证当前帧条件最优 |

[solution.py](solution.py) 是可运行的最小示例。复制为 `my_method.py`，替换 `solve(source, targets, config)` 的实现，然后用 `--algorithm my_method:solve` 运行。数组是预处理后的 uint8 RGB，源图形状为 `(H,W,3)`，目标为 `(T,H,W,3)`。返回 `(T,H*W)` 的整数排列，`assignments[t,j] = i` 表示第 t 帧位置 j 使用源像素 i。Python 包装器也可调用其他语言实现。随机算法可用 `--repeats 3 --seed 12345` 独立跑三次。每次评测选择新的结果目录。

## 随仓库提供的真实开发实例

```sh
python -m benchmark --case development-real-static-01 --algorithm sequential-exact \
  --assets-manifest data/development/assets_manifest.json --output-dir results/real-static --render
python -m benchmark --case development-real-dynamic-03 --algorithm sequential-exact \
  --assets-manifest data/development/assets_manifest.json --output-dir results/real-dynamic --render
```

这两个命令分别使用现有规格的 32×32 单帧照片和 16×16 的 16 帧弹跳球动画。输出 `result.png` 分别是 PNG 与 APNG。来源、署名、许可、哈希和转换参数见 [素材授权说明](data/development/ATTRIBUTION.md)。

## 本地照片与 GIF

```sh
python -m benchmark --source photo.jpg --target animation.gif --frames 8 --resolution 16 \
  --algorithm stationary --output-dir results/local --render
```

单帧任务可传入目标照片，或者使用目标 GIF 的第 0 帧。如需替换本地评测素材，可通过 `--assets-manifest local.json` 接入。键为 [manifest](benchmark/manifest.json) 中的实例 ID，值包含 `source`、`target`、`provenance`、`license`，路径相对于该文件。只分享具备分发授权的素材和派生结果。

## 看结果

- `metrics.json` 和 `metrics.csv` 保存每次运行的原始指标，`summary.json` 汇总完成率、失败、均值与样本标准差。`assignments.npy` 保存成功的排列。`--render` 保存 `result.png`，动态任务使用无损 APNG。
- SSIM 越高越相似，GMSD 和 RGB MSE 越低通常表示图像越接近。首帧位移、帧间位移、二阶位移、局部运动差异反映不同类型的运动开销和不连续程度，位移以像素为单位并提供归一化结果。静止图也可能获得很好的运动指标，请与图像质量一起解读。
- EPE 越小表示越接近合成参考轨迹。同色像素可能有多个视觉上等价的身份分配。像素守恒是硬约束。求解时间、峰值 RSS 和失败原因单独报告。Obamify objective 仅供参考，无综合加权总分。

## 候选预算与跨平台限制

16、32、64、128 边长的单帧预算分别为 2、5、20、60 秒，动态预算乘以帧数。常规候选上限 512 MiB，评测端压力测试候选上限 1 GiB。子进程独立评测并监控后代 RSS。RSS 采样可能漏掉瞬时峰值，线程数是对数值库的设置请求。两者都不是系统级强制隔离。跨平台支持用于组员开发调试。正式评测使用统一硬件、操作系统、Python、依赖、线程数和预算，不能直接横向比较不同个人电脑的时间或峰值 RSS。正式预算待确认。

详细公式、预处理、资源口径与失败定义见 [SPEC.md](SPEC.md)。Obamify-style 改编自 [Obamify 固定版本](https://github.com/Spu7Nix/obamify/tree/a47c288397362a4da2d67d78c4097bdcf9bc90fc)，保留 [MIT 声明](algorithms/baselines/OBAMIFY_LICENSE.txt)。

运行测试：`python -m unittest discover -s benchmark/tests -v`。
