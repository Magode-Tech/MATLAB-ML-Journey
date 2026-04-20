🌸 Iris Flower Classification - Machine Learning Project

A machine learning project that classifies iris flowers into 3 species using their sepal and petal measurements. Built with MATLAB's Statistics and Machine Learning Toolbox.

---

 📋 Project Overview

This project demonstrates a complete supervised machine learning workflow:
- Exploratory Data Analysis (EDA) with visualizations
- Data preprocessing (table conversion, train/test split)
- Model training with three different classifiers
- Model evaluation using accuracy and confusion matrices
- Automated model comparison using MATLAB's Classification Learner App

Goal: Predict the species of an iris flower (setosa, versicolor, or virginica) from 4 measurements: sepal length, sepal width, petal length, and petal width.

---

 📊 Dataset

Fisher's Iris Dataset (built into MATLAB)
- Samples: 150 flowers
- Features: 4 measurements (in cm)
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width
- Classes: 3 species (50 samples each — perfectly balanced)
  - Iris setosa
  - Iris versicolor
  - Iris virginica

---

 🛠️ Technologies Used

- MATLAB R[ 24.1.0.2537033 (R2024a)]
- Statistics and Machine Learning Toolbox
- Deep Learning Toolbox (for future extensions)

---

 🔬 Methodology

 1. Data Exploration
- Loaded built-in `fisheriris` dataset
- Converted matrix to table for better readability
- Verified class balance using `tabulate()`
- Visualized data with scatter plots and pairwise feature plots

 2. Data Splitting
- Used stratified holdout validation with `cvpartition`
- 70% training (105 samples) / 30% testing (45 samples)
- Random seed set for reproducibility (`rng(42)`)

 3. Model Training
Trained and compared three classifiers:
- Decision Tree (`fitctree`) — interpretable baseline
- K-Nearest Neighbors (`fitcknn`, k=5) — instance-based learning
- Support Vector Machine (`fitcecoc`) — multi-class margin classifier

 4. Model Evaluation
- Calculated test accuracy for each model
- Generated confusion matrices with precision/recall summaries
- Used MATLAB's Classification Learner App to compare 20+ additional models

---

📈 Results

| Model | Test Accuracy |
|-------|---------------|
| Decision Tree | 95.56% |
| K-Nearest Neighbors (k=5) | 95.56% |
| Support Vector Machine (ECOC) | 97.78% |
| Best Model (App) | SVM with 97.78% |

Key Findings:
- ✅ Setosa was perfectly classified by all models (100% precision and recall)
- ⚠️ Misclassifications occurred between versicolor and virginica due to overlapping measurements
- 📊 Petal measurements proved more discriminative than sepal measurements
- 🏆 Linear models (LDA, SVM) performed exceptionally well, indicating linearly separable classes

---

 📸 Visualizations

 Petal Measurements by Species
![Petal Scatter](plot_petal_scatter.png)

 Sepal Measurements by Species
![Sepal Scatter](plot_sepal_scatter.png)

 Pairwise Feature Plot
![Pairwise Plot](plot_pairwise.png)

Confusion Matrices
![Decision Tree Confusion Matrix](confusion_tree.png)
![KNN Confusion Matrix](confusion_knn.png)
![SVM Confusion Matrix](confusion_svm.png)

---

 📂 Project Structure
👤 Author
Tonya_Solomon Shekwomagode Aaron.

📧 Email: Shekwomagodeaaron@icloud.com
💼 Portfolio: https://github.com/Magode-Tech