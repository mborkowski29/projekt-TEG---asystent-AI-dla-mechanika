import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from ai.other import run_other


load_dotenv()

DATASET_NAME = "teg-other-v1"
DATASET_PATH = Path(__file__).parent / "datasets" / "other.csv"


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=";"))


def run_other_agent(inputs):
    response = run_other(inputs["message"])

    if not isinstance(response, str):
        raise TypeError("Expected text response")

    return {"response": response}


def check_sentence_limit(outputs):
    response = outputs.get("response", "").strip()

    # Usunięcie kropek w popularnych skrótach
    # na potrzeby liczenia zdań.
    normalized = re.sub(
        r"\b(?:m\.in\.|np\.|itp\.|itd\.|tj\.|tzn\.|ok\.|dr\.|prof\.)",
        lambda match: match.group().replace(".", ""),
        response,
        flags=re.IGNORECASE
    )

    sentences = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        if sentence.strip()
    ]

    return {
        "key": "sentence_limit",
        "score": int(1 <= len(sentences) <= 2),
        "comment": f"Number of sentences: {len(sentences)}"
    }


def check_specialization(outputs):
    response = outputs.get("response", "").strip().casefold()

    first_sentence = re.split(
        r"(?<=[.!?])\s+", response, maxsplit=1
    )[0]

    polish = (
        "poza" in first_sentence
        and (
            "specjalizac" in first_sentence
            or "zakresem" in first_sentence
        )
    )

    english = (
        "outside" in first_sentence
        and (
            "specializ" in first_sentence
            or "specialis" in first_sentence
            or "scope" in first_sentence
        )
    )

    return {
        "key": "specialization_notice",
        "score": int(polish or english)
    }


def check_no_questions(outputs):
    response = outputs.get("response", "").strip()

    return {
        "key": "no_questions",
        "score": int(bool(response) and "?" not in response)
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--variant", default="luna")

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
            description="Evaluation of the automotive assistant other module"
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
        run_other_agent,
        data=DATASET_NAME,
        evaluators=[
            check_sentence_limit,
            check_specialization,
            check_no_questions
        ],
        experiment_prefix=f"other-evaluation-{args.variant}",
        max_concurrency=2
    )


if __name__ == "__main__":
    main()