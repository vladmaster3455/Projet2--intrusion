import argparse
import json
from pathlib import Path

from src.train import predict_one, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Projet 2 - Intrusion Log Lab")
    parser.add_argument("--data", default="data/logs_lab.csv", help="CSV avec colonnes category,log")
    parser.add_argument("--model-out", default="artifacts/log_nb.joblib", help="Chemin de sauvegarde du modele")
    parser.add_argument("--metrics-out", default="artifacts/metrics.json", help="Chemin de sauvegarde des metriques")
    parser.add_argument("--test-log", default=None, help="Log brut a tester apres entrainement")
    args = parser.parse_args()

    Path("artifacts").mkdir(exist_ok=True)

    out = run_training(
        data_path=args.data,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
    )

    with open(out.metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    print("=" * 66)
    print("INTRUSION LOG LAB - RESULTATS")
    print("=" * 66)
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_weighted']:.4f}")
    print(f"Recall   : {metrics['recall_weighted']:.4f}")
    print(f"F1-score : {metrics['f1_weighted']:.4f}")
    print("-" * 66)
    print(metrics["classification_report"])

    if args.test_log:
        label = predict_one(args.model_out, args.test_log)
        print("-" * 66)
        print(f"Log test  : {args.test_log}")
        print(f"Prediction: {label}")

    print("-" * 66)
    print(f"Modele sauve dans : {out.model_path}")
    print(f"Metriques dans    : {out.metrics_path}")


if __name__ == "__main__":
    main()
