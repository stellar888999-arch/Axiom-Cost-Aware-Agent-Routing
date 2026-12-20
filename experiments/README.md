# 采集阶段

[返回离线复现说明](../README.md)

这里保留了两条评测入口和实验时的任务编号。只需核对报告中的表格时，运行仓库根目录的 `python -B run.py --core` 即可。下列采集命令适用于需要自行取得题库并复查调度的研究者。

## 运行环境

将本项目和 [Axiom v1.0.0](https://github.com/stellar888999-arch/Axiom/tree/v1.0.0) 克隆为同级目录，在本项目根目录运行。使用隔离的 Python 3.12 环境，将 Axiom 根目录加入 Python 模块搜索路径。以下示例使用 Bash。

```bash
export PYTHONPATH="$(cd ../Axiom && pwd)"
python -m pip install PyYAML pyarrow
```

在 Windows PowerShell 中设置 `$env:PYTHONPATH = (Resolve-Path ../Axiom).Path`。AppWorld 采集使用 Linux 或 WSL，依赖文件与 HLE 可分开安装。

## HLE-Diamond

按 [数据卡](https://huggingface.co/datasets/cais/hle-diamond) 的说明自行获取数据，设置 `HLE_PARQUET` 指向本地测试分片。预检核对文件 SHA-256 与任务编号，不进行推理。

```bash
python -B -m experiments.run_hle_diamond --parquet "$HLE_PARQUET" \
  --manifest experiments/manifests/hle-diamond.json --output datasets/hle-main \
  --max-output-tokens 32768 --config C0 C1 C2 C3 R0 --dry-run
```

主实验预期 25 题、125 条配置记录。独立留出使用 `hle-holdout.json`、单独的输出目录和 `C0 C1 C2 C3` 四个配置。HLE 的历史判分使用人工比对。新生成的回答需要重新判分。

## AppWorld

使用单独的虚拟环境，按 [AppWorld 安装说明](https://github.com/StonyBrookNLP/appworld) 配置 Git LFS，在新的工作目录安装固定依赖和官方数据。请保留现有 AppWorld 数据，避免在已有数据根目录中重复下载。

```bash
python -m pip install -r experiments/appworld/requirements.txt PyYAML
export APPWORLD_ROOT="$PWD/datasets/appworld"
mkdir -p "$APPWORLD_ROOT"
python -m appworld.cli install
if [ ! -d "$APPWORLD_ROOT/data" ]; then
  python -m appworld.cli download data --root "$APPWORLD_ROOT"
fi
python -B -m experiments.appworld.smoke_c0 --challenge \
  --challenge-manifest experiments/manifests/appworld.json --config C0 R0 --dry-run
python -B -m experiments.appworld.smoke_c0 --challenge \
  --challenge-manifest experiments/manifests/appworld.json --config C1 C2 C3 \
  --review-checkpoint --dry-run
```

预检分别排出 50 和 75 个任务与架构组合。实际执行时，每次运行使用独立的临时数据库与本地 API 进程，详见 [isolated_env.py](appworld/isolated_env.py)。

## 复跑边界

移除 `--dry-run` 会进入付费模型调用流程。仅在有权使用相应数据和服务的隔离环境中操作。通过环境变量提供 `DEEPSEEK_API_KEY` 与 `MUZE_API_KEY`，不要将密钥或采集输出提交到 Git。服务端点见 Axiom 的 `config/providers.yaml`。

历史请求使用 deepseek-flash（max）和 gpt-6.1-sol（high），模型别名、服务可用性和计价可能随时间变化。角色、提示与复审规则见 [角色配置](agent_architectures.py)、[HLE 执行](hle_architectures.py) 和 [AppWorld 执行](appworld/smoke_c0.py)。离线复现读取历史观测表，不会自动把新采集记录写回参考结果。
