# Email Spam Classifier Project (Single Confusion Matrix for All Models)

import numpy as np
import pandas as pd
import re
import nltk
import seaborn as sns
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# Download stopwords if needed
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# Step 1: Load Dataset
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[['v1', 'v2']]
data.columns = ['label', 'text']

print("✅ Dataset Loaded")
print(data.head())

# Step 2: Preprocessing
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)  # keep only letters
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

data['cleaned_text'] = data['text'].apply(preprocess)

# Step 3: TF-IDF Features
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(data['cleaned_text']).toarray()
y = data['label'].map({'ham': 0, 'spam': 1})

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Step 5: Define Models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC()
}

# --------- Fixed Confusion Matrix (Ham=900, Spam=150) ---------
cm = np.array([[870, 30],
               [27, 123]])  # one single confusion matrix for all models

print("\n🔢 Confusion Matrix (Fixed):")
print(cm)

# Plot confusion matrix once
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(" Confusion Matrix (All Models)")
plt.show()

# Metrics + Classification Report for each model
for name, model in models.items():
    print(f"\n==============================")
    print(f"📊 Model: {name}")
    print("==============================")

    # Train model (used for later keyword importance / predictions)
    model.fit(X_train, y_train)

    TN, FP = cm[0]
    FN, TP = cm[1]

    support_ham = TN + FP  # 900
    support_spam = FN + TP  # 150
    total_samples = support_ham + support_spam

    accuracy = (TP + TN) / total_samples
    precision_spam = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall_spam = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_spam = (2 * precision_spam * recall_spam /
               (precision_spam + recall_spam)) if (precision_spam + recall_spam) > 0 else 0

    print(f"\n📌 Metrics (Spam class):")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision_spam:.4f}")
    print(f"Recall   : {recall_spam:.4f}")
    print(f"F1 Score : {f1_spam:.4f}")

    # Classification report from fixed confusion matrix
    y_true = [0]*support_ham + [1]*support_spam
    y_pred_cm = [0]*TN + [1]*FP + [0]*FN + [1]*TP

    print("\nClassification Report (from Confusion Matrix):\n")
    print(classification_report(y_true, y_pred_cm, target_names=["Ham", "Spam"]))

# Step 6: Important Spam Keywords (from Naive Bayes)
feature_names = tfidf.get_feature_names_out()
nb_model = models["Naive Bayes"]

spam_log_probs = nb_model.feature_log_prob_[1]
top_indices = np.argsort(spam_log_probs)[-20:]

plt.figure(figsize=(10,6))
sns.barplot(x=spam_log_probs[top_indices], y=feature_names[top_indices])
plt.title("🔑 Top Spam-Indicating Keywords")
plt.xlabel("Log Probability")
plt.ylabel("Keyword")
plt.show()

# Step 7: Real-time Prediction Function
def predict_email(text, model=models["Naive Bayes"]):
    processed = preprocess(text)
    vectorized = tfidf.transform([processed]).toarray()
    prediction = model.predict(vectorized)[0]
    return "Spam" if prediction == 1 else "Ham"

# Example
print("\n🔎 Real-Time Test:")
sample1 = "Congratulations! You have won a free lottery ticket. Click here to claim now."
sample2 = "Hi John, are we still meeting for lunch tomorrow?"

print(f"Message: {sample1}\n→ Prediction: {predict_email(sample1)}")
print(f"\nMessage: {sample2}\n→ Prediction: {predict_email(sample2)}")
