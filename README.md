[forest_cover_type_prediction_readme.md](https://github.com/user-attachments/files/36380123/forest_cover_type_prediction_readme.md)
# Forest-Cover-Type-Prediction
![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-green.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)

## 📌 Project Overview

This project focuses on predicting the forest cover type (predominant kind of tree cover) from strictly cartographic variables in the **Roosevelt National Forest** of northern Colorado.

### 🎯 Objectives
1. **Exploratory Data Analysis (EDA):** Analyze the dataset's structure, distributions, and feature correlations.
2. **Model Training & Comparison:** Train and evaluate multiple machine learning classification algorithms to predict the 7 forest cover types.
3. **Production Recommendation:** Recommend the best-performing model for production and document the key challenges faced along with the techniques used to address them.

---

## 📊 Dataset Overview

* **Source File:** `train_project.csv`
* **Shape:** `15,120` rows × `56` columns (`Id`, `54` features, and `1` target column `Cover_Type`)
* **Data Quality:** `0` missing values and `0` duplicate rows.
* **Features:**
  * **10 Continuous Numerical Features:** `Elevation`, `Aspect`, `Slope`, `Horizontal_Distance_To_Hydrology`, `Vertical_Distance_To_Hydrology`, `Horizontal_Distance_To_Roadways`, `Hillshade_9am`, `Hillshade_Noon`, `Hillshade_3pm`, and `Horizontal_Distance_To_Fire_Points`.
  * **44 Binary Features (`0/1`):** 4 Wilderness Area designations and 40 Soil Type classifications.
* **Target Variable (`Cover_Type`):** 7 integer-encoded forest cover classes:
  1. Spruce/Fir
  2. Lodgepole Pine
  3. Ponderosa Pine
  4. Cottonwood/Willow
  5. Aspen
  6. Douglas-fir
  7. Krummholz

---

## 🔍 Exploratory Data Analysis (Key Findings)

* **Clean & Numeric Data:** All features are already numeric with zero null values or duplicate records, requiring minimal data cleaning.
* **Balanced Training Subset:** The training dataset (`15,120` rows) contains an equal distribution across all 7 cover types (`2,160` records per class).
* **Elevation as a Primary Predictor:** Different tree species thrive at distinct altitude ranges (e.g., `Cover_Type 7` grows predominantly at very high elevations above 3,200m, whereas `Cover_Type 4` is concentrated at lower elevations below 2,500m).
* **Sunlight & Hillshade Correlation:** `Hillshade_9am` and `Hillshade_3pm` exhibit a strong negative correlation (`-0.78`), reflecting how East-facing slopes receive morning sunlight while West-facing slopes receive afternoon sunlight.

---

## ⚙️ Data Preprocessing

1. **Feature Selection:** Dropped the non-predictive `Id` column.
2. **Train-Test Split:** Split the dataset into **80% training** (`12,096` rows) and **20% testing** (`3,024` rows) using `stratify=y` and `random_state=42` to maintain identical class proportions.
3. **Feature Scaling:** Applied `StandardScaler` for distance-based and linear models (Logistic Regression, KNN), while passing raw, unscaled features to tree-based models (Decision Tree, Random Forest).

---

## 🤖 Model Comparison & Results

Four classification algorithms were trained and evaluated on the test set:

| Model | Scaling Applied | Test Accuracy (%) |
| :--- | :---: | :---: |
| **Random Forest** (`n_estimators=100`) | No | **85.52%** |
| **Decision Tree** | No | 79.03% |
| **K-Nearest Neighbors** (`n_neighbors=5`) | Yes | 77.48% |
| **Logistic Regression** (`max_iter=500`) | Yes | 69.11% |

### 🏆 Best Model Performance (Random Forest)
* **Overall Accuracy:** `85.52%`
* **Macro Avg F1-Score:** `0.85`
* **Class-Level Highlights:**
  * Strongest performance on **Cover Type 4** and **Cover Type 7** (`0.95` F1-score each).
  * Most challenging classes to separate were **Cover Type 1** (`0.77` F1-score) and **Cover Type 2** (`0.71` F1-score).

---

## 🚀 Production Recommendation

**Random Forest** is recommended for production deployment because it:
* Achieves the highest test accuracy (`85.52%`) and strong macro F1-score (`0.85`).
* Operates directly on unscaled data, simplifying the inference pipeline.
* Naturally handles the mix of continuous topographic measurements and 44 binary soil/wilderness indicators.

---

## 🧩 Challenges Faced & Solutions

1. **Varying Feature Scales:**
   * *Challenge:* Continuous features like `Elevation` span thousands of meters, `Slope` is measured in degrees, and `Soil_Type` columns are binary (`0/1`). This degrades linear and distance-based models.
   * *Solution:* Applied `StandardScaler` selectively to Logistic Regression and KNN while keeping raw features for tree-based models.
2. **Multi-Class Evaluation:**
   * *Challenge:* Overall accuracy alone can hide poor performance on specific tree species.
   * *Solution:* Used `stratify=y` during splitting and evaluated the final model using `classification_report` (Precision, Recall, and F1-score across all 7 classes).
3. **Training Speed on High-Dimensional Data:**
   * *Challenge:* Training ensemble and distance-based models across 54 features can be computationally expensive.
   * *Solution:* Enabled parallel processing (`n_jobs=-1`) in KNN and Random Forest to utilize all available CPU cores.

---

## 🛠️ Tech Stack

* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`

---

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. **Run the notebook:**
   Ensure `train_project.csv` is in the same directory as the notebook, then launch Jupyter:
   ```bash
   jupyter notebook
   ```
