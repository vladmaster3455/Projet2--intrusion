from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import normalize_log


@dataclass
class TrainOutput:
    model_path: str
    metrics_path: str


def run_training(data_path: str, model_path: str, metrics_path: str, random_state: int = 42) -> TrainOutput:
    df = pd.read_csv(data_path)
    if "log" not in df.columns or "category" not in df.columns:
        raise ValueError("Le CSV doit contenir les colonnes log et category")

    df = df.dropna(subset=["log", "category"]).copy()
    df["clean_log"] = df["log"].astype(str).map(normalize_log)

    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_log"],
        df["category"],
        test_size=0.25,
        random_state=random_state,
        stratify=df["category"],
    )

    pipe = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=3000,
                    min_df=1,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.7)),
        ]
    )

    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)

    acc = accuracy_score(y_test, pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    report = classification_report(y_test, pred, zero_division=0)

    metrics = {
        "samples": int(len(df)),
        "classes": sorted(df["category"].unique().tolist()),
        "accuracy": float(acc),
        "precision_weighted": float(p),
        "recall_weighted": float(r),
        "f1_weighted": float(f1),
        "classification_report": report,
    }

    joblib.dump(pipe, model_path)
    pd.Series(metrics).to_json(metrics_path, force_ascii=False, indent=2)

    return TrainOutput(model_path=model_path, metrics_path=metrics_path)


def predict_one(model_path: str, raw_log: str) -> str:
    model = joblib.load(model_path)
    clean = normalize_log(raw_log)
    return str(model.predict([clean])[0])
