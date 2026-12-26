import argparse
from collections import Counter

from dotenv import load_dotenv
from langsmith import Client


load_dotenv()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--project", required=True)

    args = parser.parse_args()

    client = Client()

    examples = {
        example.id: example
        for example in client.list_examples(
            dataset_name="teg-vin-v1"
        )
    }

    runs = list(client.list_runs(
        project_name=args.project,
        is_root=True
    ))

    scenarios = Counter()

    for index, run in enumerate(runs, start=1):
        example = examples.get(run.reference_example_id)

        if example is None:
            continue

        reference = example.outputs
        scenario = reference["scenario"]

        scenarios[scenario] += 1

        print("\n" + "=" * 60)
        print("Przypadek:", index)
        print("Scenariusz:", scenario)
        print("Zapytanie:", example.inputs["message"])

        if scenario == "valid":
            print(
                "Oczekiwany pojazd:",
                reference["expected_make"],
                reference["expected_model"],
                reference["expected_year"]
            )

        print("Dane referencyjne:", reference["reference"])
        print("Odpowiedź:", (run.outputs or {}).get("response"))

        if run.error:
            print("Błąd:", run.error)

    project = client.read_project(
        project_name=args.project,
        include_stats=True
    )

    print("\n" + "=" * 60)
    print("PODSUMOWANIE")
    print("Runs:", len(runs))
    print("Scenariusze:", dict(scenarios))
    print("Cost USD:", project.total_cost)
    print("Input tokens:", project.prompt_tokens)
    print("Output tokens:", project.completion_tokens)
    print("Total tokens:", project.total_tokens)


if __name__ == "__main__":
    main()