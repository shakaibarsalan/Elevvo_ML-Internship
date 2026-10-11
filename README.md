# Elevvo ML Internship

**Four machine-learning tasks from my remote internship at Elevvo Pathways (Jul–Aug 2025): regression, clustering, imbalanced classification and a recommender system, with the results each one reached.**

![One output from each task: K-Means customer segments, the loan model's confusion matrix, regression predictions vs actual exam scores, and the MovieLens rating distribution](docs/images/overview.png)

## What it does

Each folder holds one task: a notebook plus, where it fits, the dataset it was trained on.

| Task | Problem | Methods | Data |
|---|---|---|---|
| [Student Score Prediction](Student%20Score%20Prediction/student-score-prediction.ipynb) | Predict a student's exam score from study habits and background | Linear regression, polynomial regression (degree 2) | Student Performance Factors, 6,607 students × 20 columns (included) |
| [Customer Segmentation](Customer%20Segmentation/customer-segmentation.ipynb) | Group mall customers by income and spending | K-Means with elbow and silhouette checks, DBSCAN | Mall Customers, 200 rows (included) |
| [Loan Approval Prediction](Loan%20Approval%20Prediction/Loan_Approval_Prediction_Description.ipynb) | Approve or reject a loan application | Logistic regression and decision tree, class weights vs SMOTE, cross-validation, threshold tuning | Loan approval dataset, 4,269 applications (included) |
| [Movie Recommendation](Movie%20Recommendation%20System%20Description/movie-recommendation-system-description.ipynb) | Recommend unseen movies to a user | EDA, then user-based collaborative filtering with cosine similarity | MovieLens 100K (loaded from Kaggle, not included) |

## How it works

**Student Score Prediction.**
- Categorical columns are label-encoded and the data is split 80/20.
- A linear regression sets the baseline. Degree-2 polynomial features then capture interactions, for example study hours × attendance.
- Both models predict a randomly generated student at the end.

**Customer Segmentation.**
- Annual income and spending score are standardised.
- The elbow curve (k = 1–10) and silhouette scores (k = 2–10) are plotted to check the choice of k.
- K-Means (k = 5) runs first. DBSCAN (`eps=0.5`, `min_samples=5`) is compared against it as a density-based alternative that also flags outliers as noise.

**Loan Approval Prediction.**
- The target is imbalanced: 62.2% approved, 37.8% rejected. The split is stratified 80/20 (3,415 training, 854 test).
- Everything runs inside one scikit-learn `Pipeline` with a `ColumnTransformer`, so preprocessing is fitted on training data only:
  - numeric columns: median imputation, then scaling
  - categorical columns: most-frequent imputation, then one-hot encoding
- Two ways of handling the imbalance are compared: `class_weight="balanced"` and SMOTE inside an `imblearn` pipeline.
- Checks: 5-fold stratified cross-validation, ROC and PR curves, and tuning the decision threshold for the best F1.
- The logistic-regression coefficients show what drives a decision.

**Movie Recommendation.**
- EDA covers the rating distribution, the most-rated and highest-rated films, and ratings by gender.
- On the dataset's predefined `u1.base` / `u1.test` split, it builds a user × movie matrix and computes cosine similarity between users.
- To recommend, it takes the movies other users rated above 3 and weights each rating by how similar that user is. It drops anything the target user has already seen.
- Evaluation is Precision@10 against the movies each user rated 4 or higher in the test set.

## Results

Every number below is copied from the saved notebook outputs.

**Student Score Prediction** (1,322 held-out students)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear regression | 1.016 | 2.098 | 0.689 |
| **Polynomial regression (degree 2)** | **0.611** | **1.883** | **0.749** |

The polynomial model cuts the mean error by about 40%. Both models miss the same handful of outliers, students who scored 80–100 (see the scatter in the image above).

**Customer Segmentation.** K-Means found five clear segments. Their average spending scores were 17.1 and 20.9 (low spenders), 49.5 (average) and 79.4 and 82.1 (high spenders). With the same scaling, DBSCAN found only two dense groups, averaging 43.1 and 82.8, and marked the rest as noise. On this data the five-segment K-Means split is the more useful one for marketing.

**Loan Approval Prediction** (854-application test set; F1 is for the *approved* class)

| Model | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic regression, class weights | 0.9239 | 0.9377 | 0.9732 | 0.9852 |
| **Decision tree, class weights** | **0.9813** | **0.9849** | **0.9892** | **0.9876** |
| Logistic regression + SMOTE | 0.9204 | 0.9350 | 0.9731 | 0.9851 |
| Decision tree + SMOTE | 0.9789 | 0.9831 | 0.9864 | 0.9855 |

- The class-weighted decision tree misclassified 16 of 854 applications: 7 false approvals and 9 false rejections.
- In 5-fold cross-validation on the training set, decision tree + SMOTE reached F1 0.9833 ± 0.0044 and logistic regression + SMOTE reached 0.9294 ± 0.0103.
- Moving the threshold of logistic regression + SMOTE from 0.5 to 0.523 raised its F1 from 0.9350 to 0.9376.
- **CIBIL credit score** has by far the largest coefficient (+4.12), so credit history dominates the decision.
- The saved pipeline is logistic regression + SMOTE, picked because its coefficients are easy to explain. The decision tree scores higher, if raw accuracy matters more.

**Movie Recommendation.** Precision@10 = **0.2971**. On average, about 3 of each user's top 10 recommendations were movies they went on to rate 4 or 5 in the held-out test set.

## Run it

```bash
git clone https://github.com/shakaibarsalan/Elevvo_ML-Internship.git
cd Elevvo_ML-Internship
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib jupyter
jupyter notebook
```

The notebooks were run on Kaggle and Colab, so their `read_csv` paths point to `/kaggle/input/...` or `/content/...`. Point them at the CSV in the same folder, for example:

```python
df = pd.read_csv("StudentPerformanceFactors.csv")           # Student Score Prediction
df = pd.read_csv("Mall_Customers.csv")                       # Customer Segmentation
df = pd.read_csv("loan_approval_dataset.csv")                # Loan Approval Prediction
```

For the recommender, download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) and set `data_path` to the extracted `ml-100k/` folder.

## Tech stack

Python 3.11 · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE) · Matplotlib · seaborn · joblib · Jupyter (Kaggle / Colab)

## License

The code is under the [MIT License](LICENSE). The bundled CSVs come from public Kaggle datasets and keep their original licenses. MovieLens 100K is © GroupLens Research and is not redistributed here.

## Author

**Muhammad Shakaib Arsalan**: [shakaib.vercel.app](https://shakaib.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shakaib-arsalan)
