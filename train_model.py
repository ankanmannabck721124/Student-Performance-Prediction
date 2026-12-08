"""Train and save the student performance prediction model."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from student_performance import generate_student_data, train_model

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train student performance regressors.")
    parser.add_argument(
        "--data",
        type=Path,
        help="CSV file containing the required student features and final_score.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=1200,
        help="Number of reproducible synthetic records if --data is omitted.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Directory for the model and metrics report.",
    )
    args = parser.parse_args()

    if args.data:
        data = pd.read_csv(args.data)
    else:
        data = generate_student_data(rows=args.rows, random_state=args.seed)
        data_dir = PROJECT_ROOT / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        data.to_csv(data_dir / "student_performance.csv", index=False)

    report = train_model(data, args.output_dir, random_state=args.seed)
    print(f"Best model: {report['best_model']}")
    print(f"Test MAE: {report['metrics']['mae']:.2f} points")
    print(f"Test RMSE: {report['metrics']['rmse']:.2f} points")
    print(f"Test R²: {report['metrics']['r2']:.3f}")
    print(f"Saved model and metrics to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
