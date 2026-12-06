import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError(
        "OpenRouter API key not found. Please add OPENROUTER_API_KEY to your .env file."
    )


def get_response(system_message, human_message):
    try:
        chat = ChatOpenAI(
            model="anthropic/claude-haiku-4.5",
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=0.0,
            max_tokens=1024,
        )

        messages = []

        # add system message if provided
        if system_message:
            messages.append(SystemMessage(system_message))

        # add human message
        messages.append(HumanMessage(human_message))

        # get response
        response = chat.invoke(messages)

        return response.content
    except Exception as e:
        print(f"An error occured: {e}")


system_message = "You are a helpfull assistant who explains things in a way that a 5 years-old would understand."
human_message = "What are the multi-agents structures in AI?"

response = get_response(system_message, human_message)

if response:
    print(f"System Context: {system_message}")
    print(f"Human message: {human_message}")
    print(f"\n\nResponse: {response}")