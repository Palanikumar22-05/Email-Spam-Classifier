# 📧 Email Spam Classifier

A machine learning project that classifies emails/messages as **Spam** or **Ham** using NLP and models such as Naive Bayes, Logistic Regression, and SVM over TF-IDF features.

---

## 🚀 Features

- Preprocessing of text (cleaning, stopword removal, stemming)  
- TF-IDF vectorization to convert text into numeric features  
- Training & evaluation of multiple classifiers  
- Visualization: confusion matrix, top spam keywords  
- Real-time prediction function to classify new email text  

---

## 🧰 Setup & Installation

1.Clone the repo 
   ```bash
   git clone https://github.com/Palanikumar22-05/Email-Spam-Classifier.git
   cd Email-Spam-Classifier
   
2.Install dependencies

pip install -r requirements.txt


3.Run the main script

python ESC.py


4.Test prediction (using Python REPL or script)

from spam_classifier import predict_email
print(predict_email("Free coupon just for you!"))