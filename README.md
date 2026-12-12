# SROT: Semi-Relaxed Optimal Transport for Targeted Instruction Data Selection

Official implementation of *SROT: Semi-Relaxed Optimal Transport for Targeted Instruction Data Selection* (AAAI 2027).

SROT formulates targeted instruction data selection as a semi-relaxed optimal transport problem between the gradient features of a source pool and a target task. The target marginal is fixed, the source marginal is relaxed under a capacity constraint, and source examples are ranked by their transported mass.

## Repository Structure

```
srot/
├── data_selection/
│   ├── srot_solver.py          # SROT solver (Algorithm 1)
│   ├── matching_srot.py        # Feature whitening and SROT matching
│   ├── selection_utils.py      # Utilities
│   └── write_selected_data.py  # Top-p subset export
└── scripts/
    └── select_data.sh          # Data selection script
```

## Installation

```bash
pip install -r requirements.txt
```

## Data

The source pool consists of FLAN V2, CoT, Dolly, and OpenAssistant 1. The target tasks are MMLU, BBH, and TyDiQA. Data preparation follows [open-instruct](https://github.com/allenai/open-instruct); a processed version is available [here](https://huggingface.co/datasets/princeton-nlp/less_data).

## Usage

The pipeline has three stages. Warm-up training, gradient extraction, and fine-tuning follow [LESS](https://github.com/princeton-nlp/LESS).

### Step 1: Warm-up Training and Gradient Extraction

A LoRA adapter is trained on a random 5% of the source pool, and one checkpoint is saved per epoch. At each checkpoint, projected gradient features (8192 dimensions) are computed for the source pool and for the validation set of each target task.

### Step 2: Data Selection

```bash
bash srot/scripts/select_data.sh
```

Given the gradient features from Step 1, the script solves one SROT problem per target task over the full source pool and exports the top-`p` subset to `OUTPUT_PATH/<task>/<p>/top_p<p>.jsonl`. The settings are defined at the top of the script:

| Variable | Description |
|---|---|
| `GRADIENT_PATH` | Gradient features of the source pool |
| `VALIDATION_GRADIENT_PATH` | Gradient features of the target tasks |
| `TRAIN_FILE_NAMES`, `TRAIN_FILES` | Source datasets and their training files |
| `CKPTS`, `CHECKPOINT_WEIGHTS` | Warm-up checkpoints and their weights |
| `TARGET_TASK_NAMES` | Target tasks |
| `PERCENTAGE` | Selection ratio `p` |
| `C` | Capacity parameter `c` (default: `1/p`) |
| `OUTPUT_PATH` | Output directory |

Solver hyperparameters default to the values used in the paper and can be set through the arguments of `srot/data_selection/matching_srot.py`.

### Step 3: Fine-tuning and Evaluation

The model is fine-tuned with LoRA on the selected subset and evaluated on MMLU, BBH, and TyDiQA. Evaluation follows [open-instruct](https://github.com/allenai/open-instruct).

## Citation

```bibtex
@inproceedings{du2027srot,
  title     = {SROT: Semi-Relaxed Optimal Transport for Targeted Instruction Data Selection},
  author    = {Du, Chengshuo and Yu, Meizhi and Zhong, Wenxuan and Ma, Ping and Meng, Cheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
