# RadJEPA (Custom Build)

This repository contains a custom implementation of **RadJEPA** (Radiology Joint Embedding Predictive Architecture), adapted for Chest X-ray analysis.

It is built upon the official [I-JEPA](https://github.com/facebookresearch/ijepa) codebase but heavily customized with:
*   **X-ray Data Loaders**: Native support for DICOM (`.dcm`) and standard image formats.
*   **NIH Dataset Support**: specialized handling for the NIH ChestX-ray14 multi-label dataset.
*   **Simplified Training Workflow**: Ready-to-use scripts for both pre-training and fine-tuning.

## 🛠 Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Vietanh2304/JEPA.git
    cd JEPA
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Usage

### 1. Pre-training (Unsupervised)
Train the backbone model (ViT-B/14) on unlabeled X-ray images. This allows the model to learn features without manual annotation.

1.  **Configure**: Edit `configs/radjepa-vitb14.yaml`.
    *   Change `root_path` to your image folder.
    *   Adjust `batch_size` if needed.
2.  **Run**:
    ```bash
    python main.py --fname configs/radjepa-vitb14.yaml
    ```

### 2. Fine-tuning (Supervised)
Once pre-trained, use the checkpoint to train a classifier.

#### Option A: Standard Custom Dataset
Use this if you have a CSV file (`filename`, `label`) and a folder of images.

```bash
python finetune.py \
  --pretrained_path ./logs/radjepa-vitb14/radjepa-latest.pth.tar \
  --train_csv path/to/train.csv \
  --root_dir path/to/images \
  --num_classes 2 \
  --epochs 10
```

#### Option B: NIH Chest X-ray Dataset
Use this for the NIH ChestX-ray14 dataset (Multi-label classification).

```bash
python finetune_nih.py \
  --pretrained_path ./logs/radjepa-vitb14/radjepa-latest.pth.tar \
  --train_csv path/to/Data_Entry_2017.csv \
  --root_dir path/to/images \
  --epochs 20
```

## 📂 Project Structure

*   `configs/`: Configuration files (YAML).
*   `src/`: Core source code.
    *   `datasets/`: Data loaders (`xray_loader.py`, `nih_loader.py`, etc.).
    *   `models/`: ViT model definitions.
*   `main.py`: Entry point for Pre-training.
*   `finetune.py`: Entry point for Standard Fine-tuning.
*   `finetune_nih.py`: Entry point for NIH Fine-tuning.
