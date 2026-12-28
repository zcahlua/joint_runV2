# JointGNN 服务器运行包 v2

优先回答两个问题。去掉属性以后，真实图上在第一轮之后继续观察，能多区分多少异类边对？给定一台确实能利用正确调用的执行器，只收到末端分类损失的路由头，能否在更长的图上选对调用时刻？

本包只负责第二、三步。所有输入来自服务器本地文件或包内图生成器。无需原训练权重、旧实验回执或旧目录中的任何 Python 模块。脚本不下载数据、不安装依赖、不提交调度任务。下面的命令从解压后的 `JointGNN_Run_v2/` 执行。

**本版变化**　请用新的结果根目录。原版回执不能与 v2 混用。路由器仍只训练四个头，按最早验证最优权重报告主结果，末步权重做配对敏感性检查。固定对照优先查看 balanced 和精确覆盖上限。详见 [七项建议的核对和取舍](REVIEW.md)。

## 恢复连接后的最短路径

把 `JointGNN_Run_v2.zip` 和 `JointGNN_Run_v2.zip.sha256` 放到**新的工作目录**，避免覆盖原版 JointGNN。使用已配置好的 Linux 环境，例如原项目的 `gnn270`。先在压缩包所在目录核验。

```bash
sha256sum -c JointGNN_Run_v2.zip.sha256
unzip -n JointGNN_Run_v2.zip
cd JointGNN_Run_v2
export PYTHON_BIN="$(command -v python3)"
export JOINT_RUNS="$PWD/runs_v2"
bash run.sh verify
bash run.sh plan
bash run.sh preflight --part cpu
```

- 建议 Python 3.11，基础自检使用标准库及 Bash。NetworkX 缺失时会跳过两项包含图同构和正则图的检查。真实图和标准性能测试需要 NetworkX 3.1–3.x。GPU 代码沿用原项目 PyTorch 2.6–2.x、NumPy 1.24–2.x 及适配的 NVIDIA 驱动。只在直接读取可信 PyG 缓存时需要 PyG 2.5–2.x。使用已有环境，脚本以 `-I` 隔离用户站点和 `PYTHONPATH`。
- `preflight --part cpu` 检查 NetworkX，`--part pyg` 还检查 PyTorch 和 PyG。单卡分配后，`--part profile` 检查计时模块需要的 PyTorch 和 NetworkX，`gpu-check` 核实 CUDA 可用性和唯一可见卡。若 `-I` 下缺包，先把 `PYTHON_BIN` 指向已有的、依赖装在自身 site-packages 的解释器。导入检查不保证二进制兼容或训练成功。
- `verify` 校验源码摘要，运行内置合成样例与协议测试。它不会验证 CUDA、实际数据、训练收敛或服务器可用性。完整实验定义见 [PROTOCOL.md](PROTOCOL.md)。需要交给远端助手时可使用 [Antigravity_服务器执行.txt](Antigravity_服务器执行.txt)。
- 下方示例的输入路径以解压目录为基准。按实际缓存位置设置变量。没有对应数据时可以先执行 GPU 队列，训练样本全部在包内生成。不同终端需要重新设置相同的 `PYTHON_BIN` 和 `JOINT_RUNS`。

### A　CPU 队列

已有第 12 轮 `data/zinc.jsonl` 及同目录 `zinc.jsonl.source.json` 时可用下例。`TU_ROOT` 可选，下面假设三个 TU 数据集各有子目录。

```bash
export ZINC_JSON="$PWD/../data/zinc.jsonl"
export TU_ROOT="$PWD/../data/TU"
bash queue.sh cpu
```

如果只有可信 PyG 缓存，改用以下入口。`ZINC_PYG` 指向包含 `subset/processed/val.pt` 的根目录。切换输入来源时使用新的输出目录。

```bash
unset ZINC_JSON ZINC_TRAIN_JSON
export ZINC_PYG="$PWD/../data/ZINC"
bash queue.sh cpu
```

CPU 队列依次运行 ZINC 验证主面板、排除与训练集同构图的敏感性面板，以及能找到的 MUTAG、PROTEINS、COLLAB，再导出汇总。旧版有序导出及已有 train.pt 的 PyG 缓存自动运行敏感性面板。若分别持有验证和训练 JSONL，设置 `ZINC_JSON` 为验证文件并另设 `ZINC_TRAIN_JSON` 为训练文件。若只有验证集，队列记录敏感性面板跳过原因。下列前两条单独运行示例适用于有序合并文件，单独划分时第二条另加 `--train-data "$ZINC_TRAIN_JSON"`。未设置的输入会列为跳过，已提供的输入解析失败会保留错误退出码并尝试其他独立面板。无输入时不会生成结果。若要先拿最重要的一张表，可只运行第一行。

```bash
bash run.sh real --dataset ZINC --split val --data "$ZINC_JSON"
bash run.sh real --dataset ZINC --split val --data "$ZINC_JSON" --exclude-train
bash run.sh real --dataset MUTAG --data "$TU_ROOT"
bash run.sh real --dataset PROTEINS --data "$TU_ROOT"
bash run.sh real --dataset COLLAB --data "$TU_ROOT"
```

### B　单卡首批

先查看调度器分配、`nvidia-smi` 和当前账号已有任务。**lhu-supgpu02 上所有助手窗口及任务合计最多同时占用一张物理 GPU**。若已占用，等待该作业结束。若调度器已绑定单卡，请保留原值。手动分配时，将 `CUDA_VISIBLE_DEVICES` 设为确实已获分配且空闲的单卡编号或 UUID。不要照抄旧记录中的卡号。程序拒绝未指定、指定多卡或没有可用 CUDA 的环境。

```bash
nvidia-smi
echo "$CUDA_VISIBLE_DEVICES"
bash queue.sh gpu
```

该队列顺序执行环境核验、W/F 正则图计时、路由小跑与四种方法各五种子训练验证、浅图小跑与 D4 种子 0 八组拟合、开发集汇总。约定 20,000 次路由更新与 8,000 次浅图更新，另计小跑和评估。没有使用正式测试集。建议放在已有的长期会话或已分配作业中运行。单卡锁只约束同一主机、同一账号下本包启动的 GPU 进程，不能检测所有外部作业。

若公共核验或单卡检查失败，整队停止。计时失败会保留报错并继续两项独立训练。各模块的小跑失败只阻断本模块。发生错误时仍尝试收集完成项，队列最终返回非零。用户中断时不继续启动其他作业。计时中遇到显存预检失败或 CUDA OOM 可能留下部分 CSV，没有完成回执就不能作为完整计时结果。减小 `--nodes` 重跑应单列。

需要分段运行时可用下面的独立命令。若浅图小跑失败，可单独运行 `smoke --part router` 排查和执行路由。不要跳过对应实验自己的异常。

```bash
bash run.sh gpu-check
bash run.sh smoke
bash run.sh profile
bash run.sh router --stage train --steps 1000 --seeds 0
bash run.sh router --stage train --steps 1000 --seeds 0 1 2 3 4
bash run.sh executor --depths 4 --seeds 0 --steps 1000
```

有真实图文件时补充经验度数分箱，缺失的箱保留空缺。`--tu` 是 TU 原始文件入口。两类计时的图规模和稀疏结构不同，分表解读。

```bash
bash run.sh profile --tu "$TU_ROOT" --collection COLLAB --nodes 128
```

### C　浅图扩展和条件联合训练

先检查首批时间和显存。`expand` 总共覆盖 4 个深度 × 5 个种子 × 8 个条件，自动复用相同预算下已完成的 D4 种子 0。全量 160,000 次 FP64 更新，可能占用显著时间。资源有限时先用第一条补齐单种子深度曲线，不能据此宣称跨种子稳定。

```bash
bash run.sh executor --depths 4 5 6 7 --seeds 0 --steps 1000
bash queue.sh expand
```

只有当原始阈值分类在多个种子稳定成功，才按 [预先写明的判断规则](PROTOCOL.md) 考虑联合训练。以下用 Q 示范，可选 `Base`、`T`、`Q`、`T+Q`。先固定一个结构，并在查看任何外推结果前记录选择依据。命令只显式执行选定的一个结构，三个常规队列均不会触发它。

```bash
export VARIANT=Q
bash run.sh joint --variant "$VARIANT" --stage smoke
bash run.sh joint --variant "$VARIANT" --stage train --steps 1000
```

### D　中断、收集与明确开放测试

```bash
bash run.sh status
bash run.sh report
bash run.sh collect
```

- 常规输出在 `$JOINT_RUNS` 下，也可在子命令后指定 `--out`。`status` 校验已经登记的任务，并不代表尚未启动的任务已经完成。`report` 写出按种子及配对差汇总的 CSV，`collect` 另生成 `reports/development-*.zip`。默认三条命令均排除测试分数。汇总包只含统计表、运行参数、来源摘要、作业清单与校验值，不含权重、原图、逐例轨迹或训练日志。
- 原命令可重跑。完整任务校验摘要后跳过。中途停止时复用已完成的头或实验臂，未完成的头或臂从相同初始化重算。真实图和计时按面板重算。协议、来源或文件摘要不一致会停止。不要删锁或修改回执，先看首个错误，再使用新的 `JOINT_RUNS` 目录。为复现保留服务器端的完整原目录。
- 先锁定研究问题、参数、比较和种子。确认旧项目对相同面板的使用记录，任何已查看的测试结果均保留探索性标记。**以下是单独的开放命令，日常续跑不执行**。真实图要求相应验证集先完成。路由和联合训练要求相同预算的 5 个种子训练回执全部通过。联合实验若未启动则略过该行。单划分 JSONL 用对应的 test 文件替换 `"$ZINC_JSON"`，排除训练重叠时另传 `--train-data "$ZINC_TRAIN_JSON"`。路由一次开放同时评估 best、final，两套结果一同报告，禁止按外推表现重选。使用 PyG 时用 `--trusted-pyg "$ZINC_PYG"` 替换 `--data "$ZINC_JSON"`。

```bash
bash run.sh real --dataset ZINC --split test --data "$ZINC_JSON" --open-test
# 仅当相应的非重叠验证已完成且已明确开放该敏感性测试时执行
bash run.sh real --dataset ZINC --split test --data "$ZINC_JSON" --exclude-train --open-test
bash run.sh router --stage test --steps 1000 --open-test
bash run.sh joint --variant "$VARIANT" --stage test --steps 1000 --open-test
bash run.sh collect --include-test
```

最后一条只收集已有结果，输出 `reports/opened-*.zip`，不会评估模型。检查 `jobs.json` 的具体面板、预算、种子和完成时间。优先查看 `real_bounds.csv`、`real_deadlines.csv`、`profile_ratios.csv`、`router_seeds.csv`、`router_paired.csv`、`executor_means.csv` 和 `executor_contrasts.csv`。未运行的模块不生成对应表。


### E　首批汇总先看什么

1. `real_bounds.csv` 比对主面板与 `exclude_train=True` 的分母和等待价值，记录缺失原因。`profile_ratios.csv` 同时给出两跳支持及见证三元组饱和度。
2. `router_fixed_selection.csv` 核对验证平局。`router_validation.csv` 查看最优分数首次出现后动作余量是否仍变化。`router_exploration.csv` 按每 100 步、深度、需求位置统计预算到达与首次调用。
3. `router_paired.csv` 的 `checkpoint=best` 为主分析。`versus=balanced` 和同损失的 preview 为主要比较，`versus=selected` 只做历史对照。`router_means.csv` 核对相对于固定及首轮信息上限的覆盖率差。`router_final_minus_best.csv` 为同种子末步减最优的差，`router_checkpoint_means.csv` 为跨种子汇总。
4. `executor_summary.csv` 在相同深度、种子、结构、目标和快照下对照排序、偏置、可行共同阈值、原始分类及重编号变化。阈值诊断不参与拟合或选择权重。
