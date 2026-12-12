# AG News Classification Using Neural Networks

This repository contains the Jupyter notebook used for the AG News text-classification project. It compares three neural approaches for classifying news articles into four categories: **World, Sports, Business, and Sci/Tech**.

1. **CNN baseline** — a convolutional neural network trained from scratch with learned word embeddings.
2. **Frozen DistilBERT feature extraction** — a pretrained DistilBERT encoder is kept frozen; a dropout and linear classification head is trained on cached representations.
3. **Full DistilBERT fine-tuning** — the pretrained Transformer and its classification head are trained end-to-end.

## Repository contents

The project layout is:

```text
ag-news-classification/
├── AG_News_Colab_Notebook.ipynb
├── README.md
├── hf_models/distilbert-base-uncased # Stores the downloaded model
├── data/
│   ├── train.csv
│   └── test.csv
└── output/                 # Created by the notebook
```

The dataset files and generated model outputs are not necessarily included in the repository. Download the dataset separately and place the CSV files in `data/`.

## System requirements

### Hardware used for the experiments

The experiments reported in the project were run on the following system:

- GPU: NVIDIA GeForce GTX 1660 Ti
- Dedicated GPU memory: approximately 6 GB
- Framework: PyTorch 2.15.0
- Device: CUDA when available

The notebook can select CPU when CUDA is unavailable, but CPU execution—especially full DistilBERT fine-tuning—will be substantially slower and may require reducing batch sizes.

### Approximate experiment runtimes on the reported system

| Experiment | Approximate runtime |
|---|---:|
| CNN baseline | 7 minutes |
| Frozen DistilBERT feature extraction and classifier | 25 minutes |
| Full DistilBERT fine-tuning | 7–9 hours per run | 

These are approximate observed runtimes on the hardware above. Actual times depend on software versions, data storage, GPU utilisation, and whether model files and intermediate features are already cached.

### Software requirements

The notebook uses:

- Python
- PyTorch
- NumPy
- pandas
- Matplotlib
- seaborn
- scikit-learn
- tqdm
- Hugging Face Transformers
- Hugging Face Hub (for downloading the pretrained model)

Install the Python packages in a virtual environment. Install a PyTorch build compatible with the machine's NVIDIA driver and CUDA setup first; use the official PyTorch installation selector if necessary.
requirements.txt is also provided with the project.
```bash
python -m venv .venv
source .venv/bin/activate        # Linux
# .venv\Scripts\activate         # Windows

python -m pip install --upgrade pip
```

Install PyTorch using the command appropriate for your system from:
https://pytorch.org/get-started/locally/

Then install the remaining packages:

```python -m pip install -r requirements.txt```
OR
```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn tqdm transformers huggingface-hub jupyter
```

Check whether PyTorch can see the GPU:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```


## Dataset preparation

The project uses the AG News Classification Dataset with the official training and test CSV files.

The expected files are 

- `train.csv`
- `test.csv`
The files are expected at parent working dir as follows.
    ```PROJECT_DIR = Path.cwd().resolve()
    DATA_DIR = PROJECT_DIR / "ag_news/data"
    ```


# Find training and testing CSV and zip files
train_file = DATA_DIR / "train.csv"


Each CSV contains a class label, article title, and article description. The notebook combines the title and description into one text input and maps the four classes to:

| Label ID | Category |
|---:|---|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

Download the dataset from the source used for the project and place the CSV files in the `data/` directory. The notebook can also extract `train.csv.zip` and `test.csv.zip` if those archives are placed in that directory.

Dataset source:
https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset

## Configure paths before running

The uploaded notebook was originally run with machine-specific directories. Before executing it on another computer, update the path definitions in the notebook's data/output setup cell.


The notebook also refers to a local DistilBERT model directory and loads it with `local_files_only=True`. Download the model once before running the Transformer experiments:

```bash
huggingface-cli download distilbert/distilbert-base-uncased \
  --local-dir ./hf_models/distilbert-base-uncased
```

Or update the `TRANSFORMER_NAME` variable in the notebook to the downloaded directory:


Use this same model path for both frozen feature extraction and full fine-tuning. The tokenizer and model must be available locally because the notebook requests local-only loading.

## Running the experiments

Start Jupyter:

```bash
jupyter notebook
```

Open `AG_News_Colab_Notebook.ipynb` and execute the cells in order from top to bottom. The notebook performs data loading and cleaning, creates the stratified training/validation split, prepares the inputs, trains the models, evaluates them, and saves result files.

### Experiment 1: CNN baseline

The CNN is trained from scratch. It uses a learned embedding layer and parallel 1D convolution branches with kernel sizes 3, 4, and 5. The notebook evaluates the selected checkpoint on the official test set and saves its metrics, training history, and confusion matrix in `output/`.

### Experiment 2: Frozen DistilBERT feature extraction

The DistilBERT encoder is loaded with all encoder parameters frozen. The notebook extracts the final hidden-state representation of the first token for each article, caches the features, and trains a dropout-plus-linear classification head. The extracted features and evaluation outputs are saved under `output/transformer_feature_extractor/`.

### Experiment 3: Full DistilBERT fine-tuning

The complete DistilBERT sequence-classification model is trained end-to-end. The notebook uses a micro-batch size of 8 on CUDA, four gradient-accumulation steps (effective batch size 32), FP16 mixed precision when CUDA is available, a linear learning-rate schedule, and validation macro-F1 for checkpoint selection.

The uploaded notebook sets:

```python
FINETUNE_SEED = 999
```

To run another seed, change this value before executing the fine-tuning setup and training cells. Run each seed as a separate experiment and preserve its outputs separately so that results from different runs are not overwritten or confused. The three-seed averages in a report should only be included when the outputs for all three seeds have been generated and checked.

The fine-tuned model, tokenizer, training history, metrics, and confusion matrix are saved in a seed-specific directory under `output/`.

## Reproducibility notes

- The notebook uses random seed 42 for the initial data split and the CNN/frozen-feature baseline setup.
- The fine-tuning section has its own seed variable (`FINETUNE_SEED`), set to 999 in the uploaded notebook.
- Keep the same cleaned dataset, split, model checkpoint, sequence length, and hyperparameters when comparing experiments.
- The official test set is intended for final evaluation, not for selecting hyperparameters or checkpoints.
- The notebook identifies six exact text overlaps between the cleaned training and official test partitions. This is documented as a limitation in the project report; the reported experiment does not remove these overlaps.
- Training time is hardware-dependent. The runtimes above are observations from the system used for this project, not guaranteed execution times.

## Output files

The notebook creates an `output/` directory containing processed splits, preprocessing configuration, model checkpoints, training histories, evaluation metrics, classification reports, confusion matrices, and model-comparison results.
