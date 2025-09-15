# Predict-Wine-Quality-with-Regularization
📌 Project Overview

This project uses the Wine Quality Dataset (red & white Portuguese Vinho Verde) to predict whether a wine is good or bad based on physicochemical properties such as alcohol content, fixed acidity, sulphates, and pH.

The main challenge is overfitting — when a model performs well on training data but poorly on unseen data. To address this, the project employs regularization techniques (L1 and L2) within logistic regression to improve generalization.

🧪 Steps and Workflow
1. Exploratory Data Analysis (EDA)

Loaded dataset with pandas.

Examined features like acidity, residual sugar, chlorides, sulphates, and alcohol.

Converted quality score (0–10) into a binary classification problem:

1 = Good quality (score ≥ 7)

0 = Bad quality (score < 7)

2. Data Preprocessing

Split dataset into features (X) and target (y).

Applied StandardScaler to normalize features.

Created train/test split for model evaluation.

3. Baseline Model – Logistic Regression (No Regularization)

Trained a logistic regression model without regularization (penalty='none').

Evaluated with accuracy, precision, recall, F1-score.

4. Regularization (L1 & L2)

Implemented logistic regression with L1 (Lasso) and L2 (Ridge) penalties.

L1 regularization performs feature selection by shrinking some coefficients to zero.

L2 regularization reduces coefficients smoothly without eliminating them.

5. Hyperparameter Tuning

Used GridSearchCV to test different values of C (inverse regularization strength).

Chose the best model using cross-validation accuracy.

6. Model Evaluation

Compared baseline vs. regularized models.

Showed improved generalization with regularization.

⚙️ Technologies & Libraries

Python

pandas – data loading and preprocessing

scikit-learn – logistic regression, scaling, train/test split, hyperparameter tuning

matplotlib / seaborn – visualization and correlation analysis

📊 Results

Baseline logistic regression tended to overfit, with lower generalization on the test set.

Regularized models (both L1 & L2) achieved higher accuracy and more stable precision/recall.

Grid search confirmed the optimal C value, balancing model complexity with generalization.

🚀 How to Run
# Clone repository
git clone https://github.com/yourusername/wine-quality-regularization.git
cd wine-quality-regularization

# Install dependencies
pip install -r requirements.txt

# Run the project