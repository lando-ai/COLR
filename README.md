# COLR: Coordinated Optimization for Long-Tail Target Retrieval in Session-Based Recommendation

This repository contains the COLR implementation built on NP-MiSR. The commands below use Retailrocket as an example. Run them locally from the `COLR` directory.

## Requirements

Recommended compatible environment for the CUDA 11.3 build:

PyTorch  2.1.2
Python  3.10(ubuntu22.04)
CUDA  11.8

- Python 3.10(ubuntu22.04)
- PyTorch 2.1.2 + CUDA 11.8
- NumPy, SciPy, pandas, matplotlib, and tqdm

```bash
conda create -n colr python=3.9 -y
conda activate colr
python -m pip install torch==1.11.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install "numpy<2" scipy pandas matplotlib tqdm
```

## Data

Put the preprocessed Retailrocket files in `pretrain/datasets/retailrocket/`:

```text
train.txt
test.txt
adj_12.pkl
num_12.pkl
```

The `.txt` files are Python pickle files. The item IDs in the session and graph files must use the same mapping.

## Pretraining

```bash
cd pretrain
python main.py --dataset retailrocket --tail_geo_reg_weight 0.01
cd ..
```

## Full training and evaluation

```bash
cd basic
python main.py --dataset retailrocket --grad_recalib_alpha 0.1 --tail_cov_protect_topn 8
```


The meanings of tail_geo_reg_weight, grad_recalib_alpha, and tail_cov_protect_topn are detailed in the paper’s Hyperparameters section and Table 1.

All other COLR settings from the reported command are fixed in the source code. Replace `retailrocket` with a supported dataset identifier when running another dataset.

