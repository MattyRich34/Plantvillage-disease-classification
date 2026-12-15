# PlantVillage Plant Disease Classification (CECS 456, Project 3)

Trains a CNN (the course's demo CNN, trained from scratch) to classify PlantVillage leaf images into 38 healthy/disease classes. Details are in the project report.

## 1. Setup

Tested with **Python 3.12** on Windows with an NVIDIA GPU. (PyTorch has no builds for Python 3.15 yet.)

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

# Install PyTorch with GPU support FIRST (pick your CUDA version at https://pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Then the other libraries
pip install -r requirements.txt
```

Check the GPU is visible (should print `True`):
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. Get the data

1. Download **PlantVillage Dataset** from Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
2. Unzip it anywhere outside this repo.
3. Use the **`color`** folder (38 class subfolders) as `--data-dir` below.

`leaf-map.json` (included) records which photos show the same leaf. It comes from https://github.com/spMohanty/PlantVillage-Dataset (`leaf_grouping/`). If it's missing, download it into this folder:
```bash
curl -L -o leaf-map.json https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf_grouping/leaf-map.json
```

## 3. Run

Run from this folder. Replace the path with your own `color` folder.

```bash

python split_data.py --data-dir "C:\path\to\plantvillage dataset\color"


python train.py --data-dir "C:\path\to\plantvillage dataset\color"


python evaluate.py --data-dir "C:\path\to\plantvillage dataset\color"
```

Troubleshooting:
- Out of GPU memory: add `--batch-size 32` to `train.py`.
- Data loading errors on Windows: add `--workers 0`.
- Training says `device: cpu`: PyTorch was installed without GPU support. Repeat the PyTorch install step in section 1.

## 4. Outputs

| File | Contents |
|---|---|
| `splits/train.csv`, `val.csv`, `test.csv` | Which images are in each split |
| `splits/class_counts.csv` | Images per class in each split |
| `splits/summary.txt` | Duplicate and leaf-grouping statistics |
| `results/cnn_history.csv`, `cnn_curves.png` | Per-epoch loss/accuracy and learning curves |
| `results/cnn_metrics.json` | Test accuracy, macro-F1, weighted-F1 |
| `results/cnn_per_class.csv` | Per-class accuracy (recall), precision, F1 |
| `results/cnn_confusion.png` | Confusion matrix |
| `results/cnn_top_confusions.csv` | Most common mistakes |
| `results/cnn_errors.png` | Most confident wrong predictions |

Results are reproducible: the split is fixed by `--seed 42` and saved to CSV.

## 5. Files

| File | Purpose |
|---|---|
| `split_data.py` | Builds the leak-free split |
| `datasets.py` | Loads images from the split CSVs, applies augmentation |
| `models.py` | The CNN |
| `train.py` | Training loop (Adam, cross-entropy, best epoch by validation accuracy) |
| `evaluate.py` | Test-set metrics and plots |
| `utils.py` | Shared settings (image size, seed, device) |

## Sources

- Dataset: Hughes, D. P., and Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.
- Leaf grouping: https://github.com/spMohanty/PlantVillage-Dataset
