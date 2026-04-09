# XAI Credit Scoring Bias Analysis (SHAP & DiCE)

This project demonstrates how Explainable AI (XAI) methods can be used to detect and analyse gender-related bias in credit scoring models.

Using the German Credit dataset, two XAI techniques are applied:

* **SHAP (SHapley Additive Explanations)**
* **DiCE (Diverse Counterfactual Explanations)**

The goal is to evaluate whether these methods can reveal disparities in how male and female applicants are treated by machine learning models.

---

## Installation

### 1. Clone the repository

```
git clone https://github.com/MrKrysion/shap-dice-credit-analysis
cd shap-dice-credit-analysis
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

---

## Dataset

This project uses the **Processed German Credit Dataset**: https://zenodo.org/records/10785677/files/german_data.zip

### Setup

1. Download the dataset from the link above.
2. Extract the ZIP file. You will find a folder named `german_credit`.
3. Inside the `german_credit` folder, there is the `german_credit.csv` file.
4. Move `german_credit.csv` to the root folder of this project.

## Usage

Run the script:

```
python analysis.py
```

---

## Output

* `fig1_shap_global.png`
  → Global feature importance (SHAP)

* `fig2_shap_gender.png`
  → SHAP values by gender

* `fig3_dice_gender.png`
  → Counterfactual feature change comparison
