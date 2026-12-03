# HyperShift

HyperFold 构造二的单点多线性 PCS。主域为 $p=2^{64}-59$，另有 Goldilocks 三次扩域。协议参数、逐消息 Fiat–Shamir 前缀和字节格式见 [PROTOCOL.md](PROTOCOL.md)，测试与实验结果见 [REPORT.md](REPORT.md)。

## 构建、测试与验证

需要 Rust 1.95 或更新版本。标准构建在 x86-64 运行时选择 AVX-512 IFMA52，普通 CPU 可使用标量实现。套件脚本使用 Linux `taskset`，单次 `prove` 命令也可直接运行。

```bash
cargo build --release --locked
cargo test --release --locked
target/release/hypershift verify results/p64-8-h10-1/instance.bin
```

该文件包含可独立加载的 Setup 种子、公开承诺、开放点、声称值和完整 proof。验证进程按这些数据重建挑战，不需要原消息。已缓存依赖时可给 Cargo 加 `--offline`。以下命令可快速生成另一份 proof。

```bash
target/release/hypershift prove --domain p64 --bits 16 --pow 8 \
    --threads 8 --sample 4 --out /tmp/hypershift-demo
target/release/hypershift verify /tmp/hypershift-demo/instance.bin
```

Rust 接口为 `Params::<P64>::setup(Profile { bits: 28, pow: 20 }, seed)`、`commit`、`open`、`verify`。Commit 返回公开 `Commitment` 和私有 `Prover`，Open 消费该状态并返回 `Opening`。使用 `Commitment::to_bytes`、`Commitment::from_bytes`、`Opening::to_bytes`、`write_instance` 和 `read_instance` 保存和加载。验证入口接收公共参数、承诺、点、值和 proof 字节，含规范解码和输入耗尽检查。

## 正式套件

每个样本由独立进程生成消息、承诺、开放、序列化到磁盘，再从磁盘字节验证。每个配置用三个消息和点，每份 proof 预热 5 次后量测 30 次单线程 Verify。单次主规模峰值约 15 GiB RSS。在同一套结果中用 `CPUSET` 指定自己的物理核列表。以下掩码对应实测机器。

```bash
cargo build --release --locked
scripts/bench.sh main results-repro
scripts/bench.sh separated results-repro
CPUSET=96-103 scripts/bench.sh streaming results-repro
scripts/bench.sh physical32 results-repro
scripts/bench.sh gold results-repro
scripts/bench.sh whir results-repro
python3 scripts/summarize.py results-repro
python3 scripts/check_measurements.py results-repro
```

HyperShift 本身的构建只依赖本目录。WHIR 对照需要同级目录中的 WHIR，独立检出的准备步骤见 [WHIR 对照环境](compare-whir/README.md)。硬件、引擎、WHIR 本地版本和计时口径见报告。每个 HyperShift 样本目录含 `instance.bin`、`run.csv`、`verify.csv`、`merkle.csv`、`fold.csv` 和 `run.log`。

## Goldilocks 与 WHIR 跨规模对照

对照覆盖 $2^{24}$、$2^{26}$、$2^{28}$，同一 Goldilocks 三次扩域、消息、点、初始码率和 PoW 上限。完整口径与结果见 [WHIR-COMPARISON.md](WHIR-COMPARISON.md)。

```bash
cargo build --release --locked
cargo build --release --locked --manifest-path compare-whir/Cargo.toml
python3 scripts/matched_security.py
for bits in 24 26 28; do
    scripts/compare.sh "$bits" results-comparison-repro
    scripts/reverify_comparison.sh "$bits" results-comparison-repro
done
python3 scripts/summarize_comparison.py results-comparison-repro
```


## Verifier 后端与配对回放

[单线程优化报告](VERIFIER-REPORT.md) 包含各后端、分段、同机 WHIR、冷启动与兼容结果。公开协议和 proof 容器沿用 v1。默认 A+B。显式 `--backend` 可用 `baseline`、`a`、`b`、`ab`、`ab-table`。

从本目录运行以下命令可重放保存的配对 proof。使用 `--cpu` 指定本机对应物理核，默认 64。正式延时和分段回放分开构建。

```bash
sha256sum -c results-verifier/environment/frozen-proof.sha256
cargo test --release --locked
cargo build --release --locked
cargo build --release --locked --manifest-path compare-whir/Cargo.toml
python3 scripts/replay_verifiers.py results-verifier-repro/clean \
  --hyper target/release/hypershift --whir compare-whir/target/release/hypershift-compare-whir \
  --backends baseline a b ab ab-table

cargo build --release --locked --features verify-profile
cargo build --release --locked --manifest-path compare-whir/Cargo.toml --features verify-profile
python3 scripts/replay_verifiers.py results-verifier-repro/profile \
  --hyper target/release/hypershift --whir compare-whir/target/release/hypershift-compare-whir \
  --backends baseline a b ab ab-table --audit
python3 scripts/summarize_verifiers.py results-verifier-repro

cargo build --release --locked
python3 scripts/check_verifier_replays.py results-verifier-repro --hyper target/release/hypershift
taskset -c 0-7 target/release/hypershift prove --domain gold --bits 28 --pow 20 \
  --sample 1 --threads 8 --height 10 --out results-verifier-repro/e2e
cmp results-verifier-repro/e2e/instance.bin results-matched/28/hypershift-1/instance.bin
taskset -c 64 target/release/hypershift verify results-verifier-repro/e2e/instance.bin
```

如保有更改前的二进制，回归脚本可附加 `--frozen /path/to/old/hypershift`，逐笔比较独立进程的接受或拒绝。仓库内的测试和 `baseline` 支持无需旧二进制的重放。
