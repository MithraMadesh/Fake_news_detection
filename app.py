# -IMPORTS 
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from flask import Flask, render_template, request
import pandas as pd
import re
import requests
import nltk

# NLP
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, StackingClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

#  FLASK APP 
app = Flask(__name__)

#  NLP SETUP 
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

#  GLOBAL VARIABLES 
vectorizer = None
final_model = None
best_model_name = None

#  TRAIN MODEL 
def train_model():
    global vectorizer, final_model, best_model_name

    print(" Training Started...")

    # LOAD DATA
    true_df = pd.read_csv("True.csv", nrows=5000)
    fake_df = pd.read_csv("Fake.csv", nrows=5000)

    true_df["label"] = 1
    fake_df["label"] = 0

    df = pd.concat([true_df, fake_df], ignore_index=True)
    df = df[["title", "text", "label"]]

    #  CLEAN TEXT -
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"[^a-zA-Z ]", " ", text)

        words = nltk.word_tokenize(text)

        words = [
            lemmatizer.lemmatize(word)
            for word in words
            if word not in stop_words and len(word) > 2
        ]

        return " ".join(words)

    df["content"] = (df["title"] + " " + df["text"]).apply(clean_text)

    X = df["content"]
    y = df["label"]

    #  TF-IDF
    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(X)

    #  TRAIN TEST SPLIT 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    #  MODEL 1: BAGGING -
    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=10
    )
    bagging.fit(X_train, y_train)

    #  MODEL 2: BOOSTING 
    boosting = AdaBoostClassifier(n_estimators=25)
    boosting.fit(X_train, y_train)

    #  STACKING 
    estimators = [
        ('bagging', bagging),
        ('boosting', boosting)
    ]

    stack_model = StackingClassifier(
        estimators=estimators,
        final_estimator=DecisionTreeClassifier(),
        passthrough=False
    )
    stack_model.fit(X_train, y_train)

    #  EVALUATION 
    def evaluate(model):
        pred = model.predict(X_test)
        return (
            accuracy_score(y_test, pred),
            precision_score(y_test, pred),
            recall_score(y_test, pred),
            f1_score(y_test, pred)
        )

    bag_acc, bag_prec, bag_rec, bag_f1 = evaluate(bagging)
    boost_acc, boost_prec, boost_rec, boost_f1 = evaluate(boosting)
    stack_acc, stack_prec, stack_rec, stack_f1 = evaluate(stack_model)

    #  SCORING FUNCTION 
    def score(acc, prec, rec, f1):
        return (0.25 * acc) + (0.25 * prec) + (0.25 * rec) + (0.25 * f1)

    bag_score = score(bag_acc, bag_prec, bag_rec, bag_f1)
    boost_score = score(boost_acc, boost_prec, boost_rec, boost_f1)
    stack_score = score(stack_acc, stack_prec, stack_rec, stack_f1)

    #  BEST MODEL SELECTION 
    if bag_score > boost_score and bag_score > stack_score:
        final_model = bagging
        best_model_name = "Bagging"

    elif boost_score > stack_score:
        final_model = boosting
        best_model_name = "Boosting"

    else:
        final_model = stack_model
        best_model_name = "Stacking"

    # PRINT RESULTS -
    print("\n MODEL PERFORMANCE")

    print("\nBagging:", bag_acc, bag_prec, bag_rec, bag_f1)
    print("Boosting:", boost_acc, boost_prec, boost_rec, boost_f1)
    print("Stacking:", stack_acc, stack_prec, stack_rec, stack_f1)

    print("\n🏆 BEST MODEL:", best_model_name)


# -- NEWS API 
API_KEY = "31d5cc335ad54719a5fc279a1956a534"

def verify_news(news):
    try:
        url = f"https://newsapi.org/v2/everything?q={news[:100]}&apiKey={API_KEY}"
        r = requests.get(url, timeout=5)
        data = r.json()

        if data.get("totalResults", 0) > 0:
            return " Found in NewsAPI"
        else:
            return " Not Found in NewsAPI"
    except:
        return "⚠ API Error"


#  FLASK ROUTES -
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]

    cleaned = news.lower()
    cleaned = re.sub(r"[^a-zA-Z ]", " ", cleaned)

    vec = vectorizer.transform([cleaned])

    pred = final_model.predict(vec)[0]

    result = " REAL NEWS" if pred == 1 else " FAKE NEWS"
    api_result = verify_news(news)

    return render_template(
        "index.html",
        prediction=result,
        api=api_result,
        model=best_model_name
    )


#  RUN APP 
if __name__ == "__main__":
    print(" App Started")
    train_model()
    app.run(debug=True)