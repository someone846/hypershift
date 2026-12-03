# WHIR 对照环境

从 HyperShift 仓库根目录执行。下面的命令准备同级 WHIR 仓库，固定到实验版本，只应用 harness 所需的证明字节计数接口与可选 profiling 改动。已有 WHIR 工作目录可继续使用。

```bash
git clone https://github.com/worldfnd/whir.git ../whir
git -C ../whir checkout --detach 83bc41744c994aa182c547d43c73ce3d1f76d04d
git -C ../whir apply "$PWD/compare-whir/whir-profile.patch"
cargo build --release --manifest-path compare-whir/Cargo.toml
```

初次构建允许 Cargo 根据独立 WHIR checkout 更新锁文件。原始测量环境额外装载了本地 `pcs_bench_fields`，对照 harness 不调用该包。锁文件更新后可按项目根目录的命令使用 `--locked`。原始工作区状态和测量结果见 [跨规模对照](../WHIR-COMPARISON.md) 和 [Verifier 报告](../VERIFIER-REPORT.md)。
