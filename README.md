# Credit Card Fraud Detection

A machine-learning project for classifying credit-card transactions as potentially **fraudulent** or **legitimate**. The project explores Logistic Regression, Decision Tree, and Random Forest models, together with preprocessing, class-imbalance handling, model evaluation, and threshold analysis.

**GitHub repository:** https://github.com/khinemok/credit_card_fraud_detection

## Project workflow

The project includes an interactive pipeline runner (`run_all.py`). From the repository root, run:

```bash
python run_all.py
```

The runner presents a menu of analysis and modelling stages:

1. Exploratory data analysis (EDA)
2. Data validation and chronological split
3. Preprocessing and train-only scaling
4. Verification of Phase 3 output row counts
5. Baseline model training
6. Class-weighted model training
7. SMOTE model training
8. Phase 4.4 validation comparison
9. Threshold trade-off analysis
10. RQ4 feature association analysis
11. RQ4 prediction consistency check
12. RQ5 independent-fit stability analysis
13. RQ5.5 frozen final-test evaluation
14. Run the core pipeline (Stages 1–10)
15. Quit

The frozen final-test evaluation should only be run after the model and decision threshold have been selected and frozen.

> **Note:** The exact scripts, file paths, dependencies, and generated outputs may change as the repository evolves. Confirm the available entry points and project configuration in your local checkout before running individual stages.

## Prerequisites

Install the following before starting:

- Python 3.10, or another version supported by the project dependencies
- Git
- Visual Studio Code or another code editor (optional)
- The project dataset

Check that Python and Git are available:

```bash
python3 --version
git --version
```

On Windows, use `python --version` if `python3` is not recognized.

## Clone the repository

Open Terminal (macOS/Linux) or PowerShell (Windows), navigate to your preferred project directory, and run:

```bash
git clone https://github.com/khinemok/credit_card_fraud_detection.git
cd credit_card_fraud_detection
```

If you already have a local copy and want to retrieve the latest changes:

```bash
git pull
```

## Set up a virtual environment

A virtual environment keeps this project's Python packages separate from other projects.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

When the environment is active, the terminal usually displays `(.venv)` at the beginning of the prompt.

If PowerShell blocks environment activation, use an approved local execution policy or activate from Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## Install dependencies

First, check whether the repository contains a `requirements.txt` file:

```bash
ls
```

On Windows PowerShell, use:

```powershell
dir
```

If `requirements.txt` is present, install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

If the repository does not contain a requirements file, inspect the project imports and instructions before installing packages. Common packages used in this type of project include:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn shap
```

## Obtain the dataset

The project uses the Credit Card Fraud Detection dataset hosted on Kaggle:

- **Dataset:** [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Download the dataset from Kaggle and place the required dataset file in:

```text
data/raw/
```

Make sure you comply with the dataset provider's terms and any applicable conditions when using or sharing the data. The dataset itself should not be committed to the repository unless its terms permit redistribution.

## Find scripts and notebooks

To list Python scripts and Jupyter notebooks from the repository root on macOS/Linux:

```bash
find . -name '*.py' -not -path './.venv/*'
find . -name '*.ipynb' -not -path './.venv/*'
```

On Windows PowerShell:

```powershell
Get-ChildItem -Recurse -Include *.py,*.ipynb
```

Review the project files or notes to identify the intended entry point for a specific analysis or model-training stage.

## Run the pipeline

From the repository root, with the virtual environment activated and the dataset in the expected location:

```bash
python run_all.py
```

Follow the menu prompts to select an individual stage, run the core pipeline, or quit. Check the script and its configuration for the exact input and output paths used by each stage.

## Output folder

The `output/` directory may contain generated reports, figures, predictions, evaluation metrics, or other experiment artifacts. The exact contents depend on the scripts and configuration. Run the relevant stage and check its configured output path.

Git does not track empty directories. To retain an otherwise empty `output/` directory in the repository, create a `.gitkeep` placeholder:

```bash
mkdir -p output
touch output/.gitkeep
git add output/.gitkeep
```

If files in `output/` are ignored by `.gitignore`, review the relevant rule before changing it. Do not force-add large files, credentials, private transaction data, or other files that should remain local.

## Troubleshooting

- **`python3` is not recognized:** On Windows, try `python` instead.
- **Virtual environment activation is blocked:** Use the Command Prompt activation command shown above, or follow your organization's approved PowerShell policy.
- **`requirements.txt` is missing:** Inspect the project's imports and setup notes before installing packages.
- **A script or notebook cannot be found:** List the available `.py` and `.ipynb` files and confirm the correct entry point.
- **Dataset file not found:** Confirm that the downloaded dataset is located in `data/raw/` and that its filename matches the path expected by the relevant script.
- **Expected output is missing:** Check the script's configured output path and confirm that the relevant pipeline stage completed successfully.

## Reproducibility

For reproducible experiments, use the project scripts and record the software environment and experiment configuration used for each run. In particular, retain the relevant dependency versions, model parameters, random seeds, data-splitting configuration, and selected decision threshold with the experiment results.

---

For questions or updates, please use the [GitHub repository](https://github.com/khinemok/credit_card_fraud_detection).
