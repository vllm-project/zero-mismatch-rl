# H200 Humming 与 GB200 UTCMMA 的 K256 部分和探针

本探针对比 H200 原版 Humming FP8 WGMMA 的 BI off K128 部分和、GB200 原生 FP8 UTCMMA，以及利用段内乘积余量修正 UTCMMA 的实验实现。输入为同一批有限 E4M3 字节，检查点在乘激活和权重 scale、转 BF16 之前。可独立编译，无需安装 vLLM 或下载模型权重。

## 复现

需要 Linux、Bash、xz、GNU coreutils、CUDA 开发工具和支持该工具版本的 NVIDIA 驱动。使用可见设备 0。H200 需要支持 `sm_90a` 的 nvcc，GB200 需要支持 `sm_100a` 的 nvcc。每次运行创建一个独立结果目录并打印其路径，默认位于 `$TMPDIR` 或 `/tmp`，也可以通过第二个参数指定父目录。

在仓库根目录执行下列命令。两台机器只需各自检出同一个提交。

```bash
# H200: regenerate hardware references and compare both files byte for byte.
bash benchmarks/kernels/humming_k256/reproduce.sh h200

# GB200: validate, then time 32 and 208 tiles.
bash benchmarks/kernels/humming_k256/reproduce.sh bench
```

GB200 只验正确性时使用 `check` 代替 `bench`。各入口先校验解压后的文件 SHA-256。GB200 对两种修正版配置和各个精确对照重复两次全部 raw 比较，同时单独验证实际计时 kernel 写出的两个 K128 端点。若 raw 不一致，程序退出，打印数据集、配置、样本、模式、段、坐标、seed、双方位模式，并保存单样本 `first-mismatch.input`。成功后保留两种修正版的碰撞与全量输出。全量输出 SHA-256 应为 `21cabc2a0fb289d2ee8856bfefd3928b2d9ddb5b172a84f1fbca0b2ba36d4aaa`。

## 数据与比较范围

每条输入记录为小端 FP32 seed 的 4 字节位模式、12 字节填充、按行排列的 64×256 权重字节和 16×256 激活字节。权重在进入探针前已展开，H200 与 GB200 从文件加载完全相同的编码。输出为小端 uint32，五个轴依次为样本、模式、K32 段、expert 通道、token。

| 数据集 | 记录数 | 参考 | 用途 |
|---|---:|---|---|
| collision | 2 | H200 WGMMA | 同一原生 GB200 结果对应两个不同的 H200 部分和 |
| full | 208 | H200 WGMMA | 5,111,808 个检查点，覆盖相消、舍入边界、从 MXFP4 展开的权重和有限 E4M3 输入 |
| stress | 64 | 冻结的整数模拟 | 随机有限 E4M3、相消及外部 seed |
| edge | 40 | 冻结的整数模拟 | 大乘积、次正规数、外部 seed 及跨高低字的移位 |

每条记录有三种模式，每种保留八个 K32 的 64×16 原始位模式。模式 0 检查链式前缀（第 0、4 段清零），模式 1 逐段独立 D=0，模式 2 逐段从相同外部 seed 启动 D=1。碰撞样本中，`256 + 1/64 + 1/64` 与 `256 + 1/32` 在原生 GB200 上均得到 `0x43800400`；对应 H200 首段应分别为 `0x43800000` 与 `0x43800400`。`*.native` 只存原生 UTCMMA 的两个 K128 端点，供原生性能对照自检。

GB200 修正版把四个独立的 K32 点积放进一条 UTCMMA 的四个对角块，再利用每项乘积在 H200 公共量子下的有符号余量修正原生点积，并将修正后的 FP32 值带入下一段。H200 参考直接发出 RS 形式的 `wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3`。[GB200 修正版](corrected.cuh) · [H200 位模式采集](h200_reference.cu)

## 耗时的读法

`bench` 先完成上述检查，再用同一块 GB200、同一份热输入计时。32 tile 取 full 的前 32 条，208 tile 取全量。每次逻辑调用写出两个 64×16 的 K128 端点。编码、中间读写及多 kernel 基线的所有 launch 都在计时区内，编译、分配、主机拷贝和全检查点写出在计时区外。普通 stream 和 CUDA Graph 分别报告；每轮计时 16 次调用，17 轮取中位数。Graph 捕获 16 次调用并核对节点数。结果目录中的 `run.csv` 保留每轮耗时和 `MEDIAN_US` 行，单位为 µs/调用。

| 比较项 | 32 tile | 208 tile |
|---|---|---|
| 原生 UTCMMA | native | native |
| 先前已验证的混合实现 | old_fused | old_pair |
| 最快纯整数 | 两个 integer 版本取同协议较快者 | 同左 |
| 本次修正版 | corrected32 | corrected208 |

该探针测量单投影 K256 的累加部分。完整 routed MoE 的验收还需回放相同的真实 token/expert 分布，用相同输入、权重、路由目标及路由权重核对最终输出，并在两端分别与本卡原版 Humming、原生 GB200 路径比较完整 MoE 耗时。
