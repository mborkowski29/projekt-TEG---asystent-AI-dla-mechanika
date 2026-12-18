from dotenv import load_dotenv
from ai.orchestrator import classify_message

load_dotenv()


def test_langsmith_tracing():
    message = "Rozkoduj VIN 1HGCM82633A004352"

    result = classify_message(message)

    print("Message:", message)
    print("Classification:", result)

    assert result == "vin", "Incorrect classification"


if __name__ == "__main__":
    test_langsmith_tracing()