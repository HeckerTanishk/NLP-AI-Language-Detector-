# Import Libraries
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("dataset/Language Detection.csv")

# ==========================
# First 5 Rows
# ==========================
print("\nFirst 5 Rows")
print(data.head())

# ==========================
# Dataset Shape
# ==========================
print("\nDataset Shape")
print(data.shape)

# ==========================
# Dataset Information
# ==========================
print("\nDataset Information")
print(data.info())

# ==========================
# Missing Values
# ==========================
print("\nMissing Values")
print(data.isnull().sum())

# ==========================
# Duplicate Values
# ==========================
print("\nDuplicate Values")
print(data.duplicated().sum())

# ==========================
# Number of Languages
# ==========================
print("\nLanguages in Dataset")
print(data["Language"].value_counts())


import re

# Function to clean text
def clean_text(text):
    # Convert to lowercase
    text = text.lower()

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Remove extra spaces
    text = text.strip()

    return text

# Apply cleaning
data["Clean_Text"] = data["Text"].apply(clean_text)

print("\nCleaned Data")
print(data[["Text", "Clean_Text"]].head())


# ==========================
# Feature Extraction (TF-IDF)
# ==========================

from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

# Convert text into numerical features
X = vectorizer.fit_transform(data["Clean_Text"])

# Target Variable
y = data["Language"]

print("\nFeature Matrix Shape")
print(X.shape)

print("\nTarget Shape")
print(y.shape)

# ==========================
# Train-Test Split
# ==========================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape")
print(X_train.shape)

print("\nTesting Data Shape")
print(X_test.shape)


# ==========================
# Logistic Regression
# ==========================

LR = LogisticRegression(max_iter=1000)

LR.fit(X_train, y_train)

y_pred_LR = LR.predict(X_test)

acc_LR = accuracy_score(y_test, y_pred_LR)

print("Logistic Regression Accuracy:", round(acc_LR * 100, 2), "%")


# ==========================
# Multinomial Naive Bayes
# ==========================

NB = MultinomialNB()

NB.fit(X_train, y_train)

y_pred_NB = NB.predict(X_test)

acc_NB = accuracy_score(y_test, y_pred_NB)

print("Naive Bayes Accuracy:", round(acc_NB * 100, 2), "%")


# ==========================
# Decision Tree
# ==========================

DT = DecisionTreeClassifier(random_state=42)

DT.fit(X_train, y_train)

y_pred_DT = DT.predict(X_test)

acc_DT = accuracy_score(y_test, y_pred_DT)

print("Decision Tree Accuracy:", round(acc_DT * 100, 2), "%")


# ==========================
# Random Forest
# ==========================

RF = RandomForestClassifier(n_estimators=100, random_state=42)

RF.fit(X_train, y_train)

y_pred_RF = RF.predict(X_test)

acc_RF = accuracy_score(y_test, y_pred_RF)

print("Random Forest Accuracy:", round(acc_RF * 100, 2), "%")


# ==========================
# Support Vector Machine
# ==========================

SVM = LinearSVC()

SVM.fit(X_train, y_train)

y_pred_SVM = SVM.predict(X_test)

acc_SVM = accuracy_score(y_test, y_pred_SVM)

print("SVM Accuracy:", round(acc_SVM * 100, 2), "%")


# ==========================
# KNN
# ==========================

KNN = KNeighborsClassifier()

KNN.fit(X_train, y_train)

y_pred_KNN = KNN.predict(X_test)

acc_KNN = accuracy_score(y_test, y_pred_KNN)

print("KNN Accuracy:", round(acc_KNN * 100, 2), "%")


print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(f"Logistic Regression : {acc_LR*100:.2f}%")
print(f"Naive Bayes         : {acc_NB*100:.2f}%")
print(f"Decision Tree       : {acc_DT*100:.2f}%")
print(f"Random Forest       : {acc_RF*100:.2f}%")
print(f"SVM                 : {acc_SVM*100:.2f}%")
print(f"KNN                 : {acc_KNN*100:.2f}%")


# ==========================
# Save Best Model
# ==========================

import joblib

# Save SVM Model
joblib.dump(SVM, "models/model.pkl")

# Save TF-IDF Vectorizer
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel and Vectorizer saved successfully!")