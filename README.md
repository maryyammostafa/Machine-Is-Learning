# Machine Is Learning

An academic team project exploring three Machine Learning tasks using Python and Scikit-learn: **Regression, Image Classification, and Arabic Text Classification**.

The project includes data inspection, preprocessing, exploratory data analysis, feature extraction, model training, evaluation, and an interactive GUI built with Streamlit.

## Project Overview

The project is divided into three main parts:

### Part A — Car Price Prediction (Regression)

A regression task that predicts used car prices based on vehicle features.

**Main steps:**
- Data inspection and exploratory data analysis (EDA).
- Data cleaning and preprocessing.
- Handling missing values and categorical features.
- Training and evaluating regression models.
- Comparing model performance using MAE, RMSE, and R².

**Models:**
- Linear Regression
- K-Nearest Neighbors (KNN) Regressor

### Part B — Flower Image Classification

An image classification task that identifies flower types from input images.

**Classes supported by the final GUI model:**
- Rose
- Sunflower
- Tulip

**Main steps:**
- Image loading and preprocessing.
- Image resizing and feature extraction using HOG (Histogram of Oriented Gradients).
- Feature scaling and dimensionality reduction using PCA.
- Training and evaluating classification models.

**Models explored:**
- Logistic Regression
- K-Nearest Neighbors (KNN)
- K-Means Clustering

### Part C — Arabic News Classification

An NLP classification task that automatically categorizes Arabic news articles into seven categories using the SANAD dataset.

**Supported categories:**
- Culture
- Finance
- Medical
- Politics
- Religion
- Sports
- Tech

**Main steps:**
- Dataset inspection and duplicate detection.
- Arabic text cleaning and normalization.
- Exploratory data analysis.
- Stratified training, validation, and test splitting.
- Feature extraction using TF-IDF.
- Model training and evaluation.

**Models explored:**
- Logistic Regression
- Linear Support Vector Machine (LinearSVC)

The final text classification pipeline uses TF-IDF features with LinearSVC.

## Interactive GUI

The project includes a Streamlit application that brings the three tasks together in one interface:

1. **Numerical Prediction:** Predicts car prices using the trained KNN regression model.
2. **Image Classification:** Classifies flower images.
3. **Text Classification:** Predicts the category of an Arabic news article.

The text classifier also includes a confidence-based rejection mechanism for inputs that cannot be classified reliably.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- OpenCV
- Scikit-image
- Joblib
- Streamlit
- Jupyter Notebook

## Project Structure

```text
Machine-Is-Learning/
│
├── gui/
│   └── app.py
│
├── models/
│   ├── numerical/
│   │   ├── knn_model.joblib
│   │   ├── knn_preprocessor.joblib
│   │   └── linear_regression.joblib
│   │
│   ├── images/
│   │   └── flower_classifier.joblib
│   │
│   └── text/
│       └── arabic_news_pipeline.pkl
│
├── part_a_numerical/
│   ├── data/
│   ├── notebooks/
│   ├── preprocessing/
│   └── results/
│
├── part_b_images/
│   ├── data/
│   └── notebooks/
│
├── part_c_text/
│   ├── data/
│   ├── preprocessing/
│   ├── notebooks/
│   └── results/
│       ├── eda/
│       ├── figures/
│       ├── prepared_data/
│       └── tfidf_features/
│
├── report/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/maryyammostafa/Machine-Is-Learning.git
```

### 2. Navigate to the Project Directory

```bash
cd Machine-Is-Learning
```

### 3. Create and Activate a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Dataset Downloads

The datasets used in this project are available from the following external sources. They are not included in this repository because of their size.

| Part | Dataset | Source |
|---|---|---|
| Part A — Regression | Car Price Prediction Challenge | [Download from Kaggle](https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge) |
| Part B — Image Classification | Flowers Recognition | [Download from Google Drive](https://drive.google.com/drive/folders/1rzEFpraXXLLIGPo6F6jNEpeMOdWMgOzN) |
| Part C — Text Classification | SANAD Arabic News Articles | [Download from Kaggle](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset) |

**Note:** Download each dataset separately and place its files in the corresponding project data directory before running the preprocessing scripts or notebooks.

## Running the Application

After installing the dependencies and placing the required model files and datasets in their expected locations, run the following command from the project root:

```bash
streamlit run gui/app.py
```

The application will open in your browser.

## Notes

- Dataset files are excluded from the repository because of their size.
- Large generated datasets and feature matrices are excluded from the repository. Selected evaluation figures may be included.
- The `part_c_text/results/` folders are maintained using `.gitkeep` files so their directory structure remains available on GitHub.
- Trained model files are stored separately in the shared `models/` directory.
- Some notebooks and preprocessing scripts may need to be executed before reproducing the complete training workflow.

## Project Purpose

This project demonstrates the practical application of Machine Learning concepts across numerical, image, and Arabic text data, from preprocessing and feature engineering to model evaluation and deployment through an interactive application.

---

**Machine Learning Team Project**
