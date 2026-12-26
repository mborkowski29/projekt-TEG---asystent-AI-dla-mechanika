import argparse
from collections import Counter

from dotenv import load_dotenv
from langsmith import Client

from evaluation.evaluate_other import (
    check_sentence_limit,
    check_specialization,
    check_no_questions
)


load_dotenv()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--project", required=True)

    args = parser.parse_args()

    client = Client()

    examples = {
        example.id: example
        for example in client.list_examples(
            dataset_name="teg-other-v1"
        )
    }

    runs = list(client.list_runs(
        project_name=args.project,
        is_root=True
    ))

    scenarios = Counter()
    scores = Counter()
    verified = 0

    evaluators = [
        check_sentence_limit,
        check_specialization,
        check_no_questions
    ]

    for index, run in enumerate(runs, start=1):
        example = examples.get(run.reference_example_id)

        if example is None:
            continue

        reference = example.outputs
        scenario = reference["scenario"]

        scenarios[scenario] += 1

        outputs = run.outputs or {}

        print("\n" + "=" * 60)
        print("Przypadek:", index)
        print("Scenariusz:", scenario)
        print("Zapytanie:", example.inputs["message"])
        print("Oczekiwana odpowiedź:", reference["reference"])
        print("Odpowiedź:", outputs.get("response"))

        if run.error:
            print("Błąd:", run.error)
            continue

        if not isinstance(outputs.get("response"), str):
            print("Niepoprawny format odpowiedzi")
            continue

        verified += 1

        for evaluator in evaluators:
            result = evaluator(outputs)

            scores[result["key"]] += result["score"]

            print(result["key"], ":", result["score"])

    project = client.read_project(
        project_name=args.project,
        include_stats=True
    )

    print("\n" + "=" * 60)
    print("PODSUMOWANIE")
    print("Runs:", len(runs))
    print("Verified examples:", verified)
    print("Scenariusze:", dict(scenarios))

    print("\nAutomatyczna weryfikacja:")

    for evaluator in evaluators:
        key = evaluator({"response": ""})["key"]

        print(f"{key}: {scores[key]}/{len(runs)}")

    print("\nCost USD:", project.total_cost)
    print("Input tokens:", project.prompt_tokens)
    print("Output tokens:", project.completion_tokens)
    print("Total tokens:", project.total_tokens)


if __name__ == "__main__":
    main()