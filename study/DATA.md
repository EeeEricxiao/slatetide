# Data provenance

All experiments with real logs use the **Random** arm of the [Open Bandit Dataset](https://research.zozo.com/data.html) released by ZOZO, Inc. The pinned [dataset card](https://huggingface.co/datasets/zozonext/open-bandit/blob/90a1283aecd19026caf15a0840af1176a41f6a76/README.md) lists CC BY 4.0. See the [license](https://creativecommons.org/licenses/by/4.0/) and [file sizes and SHA-256 digests](source.json). The license for our code is [MIT](../LICENSE). The source data retains its own license.

Yuta Saito, Shunsuke Aihara, Megumi Matsutani and Yusuke Narita. [Open Bandit Dataset and Pipeline. Towards Realistic and Reproducible Off-Policy Evaluation](https://arxiv.org/abs/2008.07146). NeurIPS Datasets and Benchmarks, 2021.

The upstream experiment took place on ZOZOTOWN in November 2019. Each record identifies one displayed item, its position, a binary click and a propensity for that position. The file has no explicit page identifier. The `all`, `men` and `women` names here identify the three campaigns from the dataset.
