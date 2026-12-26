import argparse
import csv
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langsmith import Client

from ai.orchestrator import classify_message


load_dotenv()

DATASETS_PATH = Path(__file__).parent / "datasets"


def load_dataset(dataset_path):
    with dataset_path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=";"))


def run_orchestrator(inputs):
    message = HumanMessage(content=inputs["message"])

    task = classify_message([message])

    return {"task": task}


def accuracy(outputs, reference_outputs):
    return {
        "key": "accuracy",
        "score": int(
            outputs.get("task") == reference_outputs["task"]
        )
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--challenge",
        action="store_true"
    )

    parser.add_argument(
        "--variant",
        default="baseline"
    )

    args = parser.parse_args()

    # Select evaluation dataset
    if args.challenge:
        dataset_name = "teg-orchestrator-challenge-v1"
        dataset_path = DATASETS_PATH / "orchestrator_harder.csv"
    else:
        dataset_name = "teg-orchestrator-v1"
        dataset_path = DATASETS_PATH / "orchestrator.csv"

    client = Client()
    rows = load_dataset(dataset_path)

    print("Dataset:", dataset_name)
    print("Wariant:", args.variant)
    print("Liczba przykładów:", len(rows))
    print("Kategorie:", dict(Counter(
        row["expected_task"] for row in rows
    )))

    if not client.has_dataset(dataset_name=dataset_name):
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Evaluation of automotive assistant task classification"
        )

        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {
                    "inputs": {"message": row["message"]},
                    "outputs": {"task": row["expected_task"]}
                }
                for row in rows
            ]
        )

        print("Dataset został utworzony.")
    else:
        print("Dataset już istnieje.")

    client.evaluate(
        run_orchestrator,
        data=dataset_name,
        evaluators=[accuracy],
        experiment_prefix=f"{dataset_name}-{args.variant}",
        max_concurrency=2
    )


if __name__ == "__main__":
    main()