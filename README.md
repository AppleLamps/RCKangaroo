# RCKangaroo · AppleLamps fork

This is a fork of [RetiredCoder’s original RCKangaroo](https://github.com/RetiredC/RCKangaroo). **RetiredCoder (RC) wrote the original solver and its GPU implementation.** AppleLamps maintains this fork and documented the Blackwell changes and benchmark results below.

RCKangaroo is an open-source NVIDIA GPU research implementation of Pollard’s kangaroo method for the elliptic-curve discrete logarithm problem (ECDLP). The results on this page are from generated benchmark instances, not live targets.

## Blackwell benchmark: 13.8% higher measured throughput

The fork’s Turbo-PTX path reached **12.24 billion steps/s**, up from **10.76–10.79 billion steps/s** for the C++ fallback, on one NVIDIA RTX PRO 6000 Blackwell Server Edition. This is a throughput comparison, not a claim that all instances finish 13.8% faster.

| Test | Observed result | What it measures |
| --- | --- | --- |
| C++ fallback | 10.757–10.788 billion steps/s | Baseline throughput |
| Turbo-PTX | 12.210–12.244 billion steps/s | Throughput on the same GPU model |
| Search comparison | 13 completed solves vs. 10 in two 38-second runs | Completed solves in fixed windows; the logs do not establish matched inputs |
| Saved-table reuse | 5 of 5 answers matched; 1.29–4.05 seconds each | Time to solve after table generation; excludes the one-time setup |

**Environment:** NVIDIA RTX PRO 6000 Blackwell Server Edition; driver 620.73.04; compiled with CUDA Toolkit 12.8.61. **Source:** [benchmark implementation commit `7f9ce41`](https://github.com/AppleLamps/RCKangaroo/commit/7f9ce4149c4d69f501be0bded07737747ead2039). The table reports measurements from the Blackwell test logs, not hardware projections.

## What this fork adds

- A native Blackwell Turbo-PTX path, with the original C++ fallback retained for reference.
- A revised search variant alongside the legacy baseline for comparison.
- Saved-table generation and reuse, with an end-to-end correctness check on generated instances.

## Credits and license

Original RCKangaroo: **RetiredCoder (RC)**, copyright 2024–2026. See the [upstream project](https://github.com/RetiredC/RCKangaroo) for the original research notes and release history. This fork retains the [GPLv3 license](LICENSE.TXT).
