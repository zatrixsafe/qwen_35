# SGLang 部署 Qwen3.5-0.8B 微调模型 —— 实战记录

> 结论先行：**SGLang 能成功 serve 本项目的微调模型，且 greedy 输出与 transformers / vLLM 逐字一致**。
> 但在这台**没有系统级 CUDA toolkit** 的机器上，SGLang 启动时要 JIT 编译 CUDA kernel，需要不少环境手术。
> **若只是要把模型跑起来，优先用 vLLM（[README](README.md) 第 6 节），更省心。** 本文档记录 SGLang 跑通的完整过程与所有坑。

测试环境：RTX 4090 (sm_89) · 驱动 580.159 · Ubuntu 22.04 · gcc 11.4 · **无 /usr/local/cuda**。

---

## 最终可用配置

- 独立环境 `qwen35-sglang`（Python 3.12）：**sglang 0.5.12.post1**（PyPI 预编译）+ torch 2.11/cu130
- `kernels` 降级到 `>=0.12,<0.13`
- 模型用转换后的完整结构 checkpoint `outputs/qwen3_5_0_8b_sft_vllm`（含 processor 配置）
- 启动：`bash serve_sglang.sh`（已封装下述全部环境变量）
- 关键 flag：`--attention-backend triton --sampling-backend pytorch`
- 关键环境变量：`USE_HUB_KERNELS=NO` + `CUDA_HOME`/`PATH`/`LIBRARY_PATH`/`LD_LIBRARY_PATH` 指向带 nvcc 的 CUDA13 toolkit

验证（greedy, temperature=0）：

| Prompt | 输出（与 transformers/vLLM 一致） |
|---|---|
| 你好，请简单介绍一下你自己 | 你好！我是基于 Qwen3.5-0.8B 微调的模型，可以回答各种问题。 |
| 用一句话说明什么是机器学习 | 机器学习是计算机通过从数据中学习规律来完成任务，而不需要为每个情况编写明确的规则。 |

---

## 踩坑全记录（按出现顺序）

### 1. 从 git main 装 sglang 失败：缺 Rust
`pip install 'git+https://github.com/sgl-project/sglang.git#...'` 报 `can't find Rust compiler`（某子依赖要编译）。
**解法**：改装 PyPI 预编译 wheel `pip install -U sglang`（0.5.12.post1，已支持 Qwen3.5 的 `qwen3_5.py`）。

### 2. `import sglang` 崩：transformers 与 kernels 版本冲突
`ValueError: Either a revision or a version must be specified.`
根因：sglang 拉了最新 `kernels 0.15.2`（version 改必填），但它装的 `transformers 5.6.0` 构造 `LayerRepository` 时没传 version；transformers 5.6.0 实际要求 `kernels>=0.12,<0.13`。
（`USE_HUB_KERNELS=NO` 不解决——崩在模块级 `_KERNEL_MAPPING` 构造，env 开关管不到。）
**解法**：`pip install "kernels>=0.12.0,<0.13"`（降到 0.12.3）。

### 3. 加载报缺 image processor
`Can't load image processor for '<ckpt>' ... preprocessor_config.json`
根因：Qwen3.5-0.8B 是多模态模型，SGLang 默认为它加载图像处理器，但 checkpoint（及官方原始模型）没带处理器配置。
**解法**：用 transformers 生成并保存处理器：`AutoProcessor.from_pretrained(base).save_pretrained(<ckpt>)`（`convert_to_vllm.py` 已包含此步，产出 `processor_config.json`）。
（注：`--language-only` 不可用——它是给"vision 编码器单独起服务"的分离式部署的，要求 `--encoder-urls`。）

### 4. JIT 编译报 "Could not find CUDA installation"
SGLang 启动时 JIT 编译 kernel（tvm_ffi / sgl_kernel），需要 `nvcc`。本机无系统 CUDA toolkit。
**解法**：设 `CUDA_HOME` 指向一套带 nvcc 的 pip CUDA13 toolkit（本项目复用了 `qwen35-serve` 环境里的 `nvidia/cu13`，它含 `bin/nvcc`）。

### 5. JIT 报 `FileNotFoundError: 'ninja'`
ninja 装在 env 里但不在 PATH。
**解法**：`PATH` 前置 `qwen35-sglang/bin`（含 ninja）。

### 6. 链接报 `ld: cannot find -lcudart`
toolkit 只有版本化 `libcudart.so.13`、且目录是 `lib` 而编译器去找 `lib64`。
**解法**：补符号链接 `lib64 -> lib` 与 `libcudart.so -> libcudart.so.13`，并设 `LIBRARY_PATH`(链接期) + `LD_LIBRARY_PATH`(运行期) 指向 `cu13/lib`。

以上修完，SGLang 成功编译 kernel、捕获 CUDA graph、`The server is fired up and ready to roll!`。

---

## 与 vLLM 的对比

| | vLLM | SGLang |
|---|---|---|
| 安装 | `pip install -U vllm` 一条命令 | 需预编译 wheel + 降级 kernels |
| 多模态 checkpoint | `--language-model-only` 跳过处理器 | 需补 processor 配置 |
| flashinfer/JIT | `VLLM_USE_FLASHINFER_SAMPLER=0` 即可完全绕开 | 仍会 JIT 编译 kernel，需 nvcc+ninja+cudart |
| 本机启动难度 | 低 | 高（需上述环境手术） |
| 文本生成结果 | 与 transformers 一致 | 与 transformers 一致 |

**建议：本机环境优先 vLLM；SGLang 作为已验证可行的备选。** 若机器装有系统级 CUDA toolkit（`/usr/local/cuda`，含 nvcc），SGLang 的坑 4–6 会自动消失，体验会好很多。

---

## 一键启动

```bash
conda activate qwen35-sglang
bash serve_sglang.sh            # 已封装全部环境变量与符号链接
# 测试
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-0.8b-sft","messages":[{"role":"user","content":"你好"}],"temperature":0,"max_tokens":64}'
```
