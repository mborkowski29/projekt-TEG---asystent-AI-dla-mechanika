import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "OpenAI API key not found. Please add OPENAI_API_KEY to your .env file."
    )


model = ChatOpenAI(model="gpt-5.4-mini")


messages = [
    SystemMessage("You are a travel guide. Answer in at most two sentences."),
    HumanMessage("What should I see in Krakow?"),
]

response = model.invoke(messages)

print(f"Response: {response.content}")