from collections import Counter
from dotenv import load_dotenv
from langsmith import Client
import argparse

load_dotenv()
parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset",
    default="teg-orchestrator-v1"
)

parser.add_argument(
    "--project",
    default="orchestrator-evaluation-3cfbc738"
)

args = parser.parse_args()

client = Client()

examples = {
    example.id: example
    for example in client.list_examples(
        dataset_name=args.dataset
    )
}

runs = list(client.list_runs(
    project_name=args.project,
    is_root=True
))

matrix = Counter()
verified = set()

for run in runs:
    example = examples.get(run.reference_example_id)

    if example is None:
        continue

    expected = example.outputs["task"]
    actual = (run.outputs or {}).get("task", "error")

    matrix[(expected, actual)] += 1
    verified.add(example.id)

    if expected != actual:
        print("Incorrect:", example.inputs["message"])
        print("Expected:", expected, "Actual:", actual)

correct = sum(
    count for (expected, actual), count in matrix.items()
    if expected == actual
)

print("Runs:", len(runs))
print("Verified examples:", len(verified))
print("Correct:", correct)
print("Confusion matrix:", dict(matrix))