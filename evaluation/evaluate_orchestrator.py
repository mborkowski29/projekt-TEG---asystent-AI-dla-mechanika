import csv
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langsmith import Client

from ai.orchestrator import classify_message


load_dotenv()

DATASET_NAME = "teg-orchestrator-v1"
DATASET_PATH = Path(__file__).parent / "datasets" / "orchestrator.csv"


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as file:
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
    client = Client()
    rows = load_dataset()

    print("Liczba przykładów:", len(rows))
    print("Kategorie:", dict(Counter(
        row["expected_task"] for row in rows
    )))

    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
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
        data=DATASET_NAME,
        evaluators=[accuracy],
        experiment_prefix="orchestrator-evaluation",
        max_concurrency=2
    )


if __name__ == "__main__":
    main()