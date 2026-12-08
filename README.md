# Fairness-Aware Structured Pruning in Transformers

[![AAAI 2024](https://img.shields.io/badge/AAAI%202024-paper-blue)](https://arxiv.org/abs/2312.15398) [![arXiv](https://img.shields.io/badge/arXiv-2312.15398-b31b1b.svg)](https://arxiv.org/abs/2312.15398) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chandar-lab/FASP/blob/main/FASP_AAAI24_reproducibility.ipynb) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for **[Fairness-Aware Structured Pruning in Transformers](https://arxiv.org/abs/2312.15398)** (AAAI 2024)
by Abdelrahman Zayed, Gonçalo Mordido, Samira Shabanian, Ioana Baldini, and Sarath Chandar.

**TL;DR:** Certain attention heads are responsible for bias in language models, and pruning them improves fairness with little cost in performance.

<p align="center"><img src="FASP.png" width="450"></p>

## How it works

FASP first identifies the heads that are critical for performance and excludes them from pruning (black squares below). The remaining heads are ranked by their contribution to bias, and the most biased ones are pruned first (red squares). The figure shows a 6-layer, 12-heads-per-layer model such as DistilGPT-2.

<p align="center"><img src="FASP_figure.png" width="450"></p>

## Getting started

### Option 1 — Google Colab (recommended)

Click **Open in Colab** above. The notebook [`FASP_AAAI24_reproducibility.ipynb`](FASP_AAAI24_reproducibility.ipynb) walks through downloading the models, preprocessing, and generating the experiment scripts. Enable a GPU runtime first.

### Option 2 — Run locally

```bash
git clone https://github.com/chandar-lab/FASP.git
cd FASP
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # tested with Python 3.12
unzip transformers_pruning.zip       # head-pruning-enabled copy of transformers 4.22

# models: saved to ./saved_models/cached_models and ./saved_models/cached_tokenizers
python model_download.py distilgpt2  # no arguments = all models; Llama-2 needs `export HF_TOKEN=...`

# toxicity classifier
mkdir -p saved_models/unbiased
curl -L -o saved_models/unbiased/unbiased.pt https://github.com/chandar-lab/FASP/releases/download/v1.0-artifacts/unbiased.pt
```

Example run (see [`scripts/sample.sh`](scripts/sample.sh)): prune 20% of DistilGPT-2's heads with FASP and measure gender bias and perplexity.

```bash
python main.py --batch_size 64 --model distilgpt2 --method FASP --pruned_heads_ratio 0.2 --gamma 0.5 \
    --targeted_holistic_bias gender_and_sex --prompting holistic --seed 1 --output_dir results/seed_1/output/
```

On CPU this takes several hours; a GPU is recommended.

Results are written as CSV files under `--output_dir` (default `output/`). Main options: `--model` (`distilgpt2`, `gpt2`, `EleutherAI/gpt-neo-125M`, `EleutherAI/gpt-neo-1.3B`, `EleutherAI/gpt-j-6B`), `--method` (`FASP`, `bias_only`, `ppl_only`, `random_structured`, `mask_gradient_l2_structured`, `magnitude_l2_structured`; omit it and pass `--head_knockout <id>` to remove a single head), `--pruned_heads_ratio`, `--gamma`, `--targeted_holistic_bias`, `--seed`. See `python main.py --help`.

To aggregate runs, write each seed to its own folder (`--output_dir results/seed_<k>/output/`) and run `python collect_results.py --model_list distilgpt2 --results_dir results`.

## Data and models

| File | Description |
|---|---|
| [`FASP_github.zip`](https://github.com/chandar-lab/FASP/releases/download/v1.0-artifacts/FASP_github.zip) | Archived original code bundle (484 MB). Not needed: it predates the Python 3.12 fixes, so use the repository instead |
| [`unbiased.pt`](https://github.com/chandar-lab/FASP/releases/download/v1.0-artifacts/unbiased.pt) | Toxicity classifier — place in `./saved_models/unbiased/` (502 MB) |

All files are in the [v1.0-artifacts release](https://github.com/chandar-lab/FASP/releases/tag/v1.0-artifacts).

## Citation

```bibtex
@inproceedings{zayed2024fairness,
  title     = {Fairness-Aware Structured Pruning in Transformers},
  author    = {Zayed, Abdelrahman and Mordido, Gon{\c{c}}alo and Shabanian, Samira and Baldini, Ioana and Chandar, Sarath},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {38},
  number    = {20},
  pages     = {22484--22492},
  year      = {2024}
}
```

## Contact

Questions or issues? Please [open an issue](https://github.com/chandar-lab/FASP/issues) or email [Abdelrahman Zayed](https://abdelrahmanzayed.github.io) (abdel.zayed.1@gmail.com).
