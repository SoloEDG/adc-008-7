# ADC-008 · Native GEMM Fusion Lab

真实 C++/Metal FP32 `A[M,K] × B[K,N] + bias[N] → ReLU` 基线。未融合路径保存 GEMM、Bias、ReLU 三个输出，融合路径在 GEMM epilogue 写最终结果；两者均对独立 double 累加参考做校验。保留 GPU 题材，无浏览器模拟 GPU 数值。

## 运行

本次验证环境：macOS 26 / Darwin 25.5、Apple M4、Apple clang 21、Node/Vite。安装 Xcode Command Line Tools，`npm ci` 后：

```sh
npm run test:all
npm run bench:native
npm run dev -- --host 127.0.0.1
./native/bench --backend cpu --shape 127,65,131 --repeats 11
./native/bench --backend metal --shape 127,65,131 --repeats 11
./native/service --mode replay --trace burst --batch 16 --summary-only
./native/service --mode replay --trace sparse --batch 16 --summary-only
```

`--shape M,K,N` 为正整数，各维度最大 2048；默认三个形状含 127×65×131 尾部。`--repeats` 允许 2–1000。未知选项/非法形状返回非零。输入为固定 seed=20261209 的 xorshift32、有正负数。每条路径预热 3 次，逐次样本校验、输出所有耗时样本、中位数（偶数样本取中间两项平均）、误差和 checksum。误差检查采用 `abs(actual-reference) <= 1e-4*(1+abs(reference))`，仅为 FP32 基线的测试容差，不宣称覆盖极端消减或任意规模的数值保证。

`npm run bench:native` 生成 `public/benchmark.json`；网页只读取这份可复现测量快照，CPU 与 Metal 分开展示。GPU 数值校验失败立即失败；GPU 初始化/编译/执行失败时记录 `blocked` 和原因，绝不回退为 CPU 并标为 GPU。直接 Metal CLI 同时以非零退出。原根目录题面尚未重写，不代表本次基线能力或验收通过。

## 指标边界

CPU 为 steady_clock 真实批量内核墙钟时间：每组调用次数倍增到累计至少 0.1ms，除以实际调用数得到单次耗时，JSON 的 batchIterations 记录每组次数，避免极小矩阵落到时钟分辨率以下而导出零耗时；Metal 为完成 command buffer 的真实 GPUStartTime/GPUEndTime，包含其中的三个或一个 dispatch。分配、管线编译、host 上传和结果读取不在内核计时内。每个样本都等待完成后比对参考。基线先测未融合后测融合，未做交错随机化或统计置信推断，不把单批中位数差异当作普适加速结论。

`bufferBytes` 是每次执行所需输入和输出/中间张量的逻辑容量计算，不是实测 GPU 内存峰值；独立参考和 host 读回数组不计入它。`processPeakRssBytes` 是 getrusage 获取的整个进程 RSS 高水位，包括参考、host staging 和运行时，不能解释为单个 kernel 或显存峰值。寄存器数未测量，页面不提供代理值。GPU 时间不包含端到端调度/拷贝延迟。

当前 Metal 实现是一线程一输出的直接 GEMM，CPU 为行连续累加；服务可把同模型向量请求组成一次提交，但没有 autotune、tensor core、低精度量化、稀疏、异形矩阵批处理、stride、反向梯度或异步流水线。CPU 算法头文件是标准 C++，当前 CLI 依赖 macOS Foundation/Metal，其他系统需另接构建入口，不宣称跨平台验证完成。

## 最小请求服务

`native/service` 是常驻的真实 Metal 推理进程。启动时固定加载 seed=20261209 的一套 FP32 权重和偏置，接收长度 64 的向量，返回长度 32 的 ReLU 输出。`--mode stdin` 从 JSONL 逐行接收 `{"id":"req-1","vector":[64 个有限数值]}`；同次运行 id 不得重复。接纳时记录单调时钟、复制输入并放入有界队列，设备空闲就从队列取至多 `--batch` 个请求，使用现有 fused 核提交一个真实 Metal command buffer，完成后按 id 回填。默认批上限 16（允许 1–32）、等待队列上限 256（`--queue` 可调）；不主动等满批。非法输入、重复 id 与队列满会返回带原因的 `reject`，GPU 失败返回 `failure`，EOF 时排空已接纳请求。`--summary-only` 仅省略成功请求的逐项输出，数值参考校验由 `--verify` 单独控制。

回放模式 `--mode replay --trace burst|sparse` 走同一队列与 Metal 路径：burst 为 128 个请求、计划间隔 0.025 ms；sparse 为 20 个请求、计划间隔 1 ms。向量由固定规则生成；报告附 `traceVersion`、模型和已接纳输入的 SHA-256。`--verify` 逐项与独立 double 累加参考核对，报告最大缩放误差；稳态性能测量不启用时 `verified=false` 且误差为 `null`，避免把参考计算放进服务关键路径。报告包含接纳/完成/拒绝/失败数、批次数与批大小、队列高水位、吞吐、p50/p95/p99 端到端延迟及原始样本、队列等待、GPU 时间。端到端延迟从实际接纳到 GPU 完成，含打包、提交、等待与读回，不含启动时模型/管线编译。进程报告的 `ownedMetalPeakBytes` 是服务自有 Metal 资源的 `allocatedSize` 合计，`sampledDevicePeakBytes` 是 `MTLDevice.currentAllocatedSize` 在创建和批完成处的采样高水位，`processPeakRssBytes` 是整个进程 RSS 高水位；三者均不等于物理显存驻留峰值。回放到达时间是实验负载，不是产品 SLO；尚无可用于题面的延迟或资源阈值。

## 可变长度因果上下文推理

在单向量请求之外，服务支持把一个请求表达为**多个位置**的序列，并保证位置 `t` 的输出只取决于同一请求（或同一会话）内 `0..t` 的先前位置。语义核心在平台无关的 `native/sequence_core.hpp`（纯 C++17），Metal 服务与可移植 CPU 服务共用同一份校验、会话与截断代码；模型是固定 seed 的因果 RNN：`h_t = ReLU(W·x_t + U·h_{t-1} + b)`，输入宽 64、隐状态宽 32。循环权重 `U` 按 0.05 缩放为收缩矩阵，使 ReLU 递归在最长 1024 上下文内保持有限且条件良好；累加顺序（bias、输入循环、循环循环，标量 FP32）在 CPU 与 Metal 两条路径上逐字一致，并以 `-ffp-contract=off` / `fastMathEnabled=NO` 关闭 FMA 收缩，保证整体与分段到达**逐位相同**。

请求形态（JSONL，与向量请求可在同一流交错）：

- 整体到达（无会话、零初始隐状态）：`{"id":"q","sequence":[[64 数],...],"contextLimit":128,"truncate":false}`。
- 分段到达（会话累积）：同样的字段加 `"sessionId":"sess-a"`。会话在首个分段时按其 `contextLimit` 建立，后续分段必须带相同上限，否则以 `context_limit_mismatch` 拒绝；同一批内同一会话至多取一个分段，递归顺序因此严格确定。
- 每次序列响应 `sequence_result` 返回**当前全部可见位置**的逐位置输出，并附 `contextStart`、`positions`、`segmentPositions`、`contextWindow`、`droppedPositions`、`truncated`、`oneShot`。

上下文边界与拒绝（全部确定性、可重复）：

- 空序列或行宽不等于 64：分别以 `empty_sequence`、`invalid_sequence_width` 拒绝；NaN/Infinity 单元以 `nonfinite_value` 拒绝；`contextLimit` 越界（允许 1–1024）以 `invalid_context_limit` 拒绝。
- 超过 `contextLimit` 且未声明 `truncate`：以 `context_limit_exceeded` **硬拒绝**，会话状态不变。
- 显式 `"truncate":true`：丢弃最旧位置直到窗口不超过上限。截断语义是“遗忘被驱逐前缀”——保留窗口从零隐状态重新计算，因此截断窗口与对同一保留窗口的全新 one-shot 请求**逐位相同**；响应以 `truncated:true`、`droppedPositions` 明确标注。
- 长短序列交错时，会话之间状态互不可见；独立 one-shot 请求不建立也不触碰任何会话。

### 验收界限（语义负载）

`--mode replay --trace causal` 内置交错负载：长短序列混合，每个分段序列都配一份相同输入的整体 one-shot 对照，含一个触发截断的 130 长度会话。界限在服务内强制执行并由 `scripts/test-sequence-service.py` 复核，报告 `acceptance` 块逐项给出 `passed` 与 `allPassed`：

| 维度 | 界限 | 口径 |
| --- | --- | --- |
| 结果差分 | 整体 vs 分段 `segmentDriftMaxAbs = 0`（逐位相等，非容差近似） | 合法上下文相同的每个位置；截断只在相同保留窗口间比较 |
| 数值正确性 | 对独立 double 参考的最大缩放误差 ≤ `1e-4` | `--verify` 时计算，非有限输出直接失败 |
| 逐请求 p95 延迟 | 可移植 CPU ≤ 50 ms（端到端，含排队/计算） | `p95LatencyMs`，原始样本随报告返回；这是本机 CI 负载界限，不是产品 SLO |
| 峰值工作集 | 进程 RSS ≤ 256 MiB；逻辑工作集受 `contextLimit` 线性约束 | `processPeakRssBytes` 与 `logicalPeakWorkingSetBytes`（模型参数 + 会话历史 + 当批输入输出） |

可移植产物 `native/build/service-portable` 在任意 C++17 主机构建运行，便于在无 Metal 设备时验证全部因果语义；Metal 服务 `native/service`（仅 macOS）实现同一协议，`causal_seq` kernel 用一个线程组承载一条序列、线程组屏障在时间步间同步，避免逐时间步提交 encoder。`SEQ_SERVICE=/path/to/binary python3 scripts/test-sequence-service.py` 可对任一实现跑同一套验收。

## 验证与候选状态

`npm run test:all` 覆盖手算矩阵、输入敏感性、重复执行、单元素/尾部、CPU ASan/UBSan、CPU/Metal double 参考差分、固定 seed、非法输入、请求身份与数值、突发/稀疏回放、前端类型/报告契约/构建。GPU 路径需要可访问的 Metal 设备；无设备时该项 blocked，不算通过。

可变长度上下文的验证不依赖 Metal：任何主机上 `sh scripts/build-native.sh` 都会构建 `native/build/test-sequence`（因果性、整体/分段逐位一致、会话隔离、截断、拒绝可重复性、1024 全上下文有限性）与 `native/build/service-portable`，`python3 scripts/test-sequence-service.py` 跑 11 项服务级验收（含 `--trace causal` 的联合门槛），并用 ASan/UBSan 构建再跑一遍同一套件。Metal `.mm` 与 `test-cpu` 仅在 Darwin 构建；非 Darwin 主机构建脚本会明确提示跳过 Metal 目标，可移植产物仍完整验证因果语义。

外部审计在 `../.pinru-audits/adjustment-20261209/adc-008/`，含 RED/GREEN、sanitizer、真实 JSON、CLI 缺口探测和服务基线复测。原 G8 的请求服务能力已成为工程基线；其余研究方向须按新快照重新核验，不能沿用旧题证据。未修改共享题库或 acceptance。

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-008_提示词_1209.md)，按当前真实 Metal 服务整理，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
