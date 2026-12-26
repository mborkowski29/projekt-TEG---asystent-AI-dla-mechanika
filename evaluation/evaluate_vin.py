import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from ai.vin_agent import run_vin_agent


load_dotenv()

DATASET_NAME = "teg-vin-v1"
DATASET_PATH = Path(__file__).parent / "datasets" / "vin.csv"


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=";"))


def run_vin(inputs):
    response = run_vin_agent(inputs["message"])

    return {"response": response}


def check_vehicle_data(outputs, reference_outputs):
    # Automatic evaluation of successfully decoded VINs
    if reference_outputs["scenario"] != "valid":
        return {
            "key": "vehicle_data_accuracy",
            "score": None,
            "comment": "Requires manual evaluation"
        }

    response = outputs.get("response", "").casefold()

    expected_values = [
        reference_outputs["expected_make"],
        reference_outputs["expected_model"],
        reference_outputs["expected_year"]
    ]

    missing = [
        value
        for value in expected_values
        if not re.search(
            r"\b" + re.escape(value.casefold()) + r"\b",
            response
        )
    ]

    return {
        "key": "vehicle_data_accuracy",
        "score": int(not missing),
        "comment": (
            "Missing: " + ", ".join(missing)
            if missing
            else "Make, model and model year found"
        )
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        default="baseline"
    )

    args = parser.parse_args()

    client = Client()
    rows = load_dataset()

    print("Dataset:", DATASET_NAME)
    print("Wariant:", args.variant)
    print("Liczba przykładów:", len(rows))

    print("Scenariusze:", dict(Counter(
        row["scenario"] for row in rows
    )))

    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="Evaluation of the automotive assistant VIN agent"
        )

        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {
                    "inputs": {
                        "message": row["message"]
                    },
                    "outputs": {
                        "scenario": row["scenario"],
                        "vin": row["vin"],
                        "expected_make": row["expected_make"],
                        "expected_model": row["expected_model"],
                        "expected_year": row["expected_year"],
                        "reference": row["reference"]
                    }
                }
                for row in rows
            ]
        )

        print("Dataset został utworzony.")
    else:
        print("Dataset już istnieje.")

    client.evaluate(
        run_vin,
        data=DATASET_NAME,
        evaluators=[check_vehicle_data],
        experiment_prefix=f"vin-evaluation-{args.variant}",
        max_concurrency=2
    )


if __name__ == "__main__":
    main()