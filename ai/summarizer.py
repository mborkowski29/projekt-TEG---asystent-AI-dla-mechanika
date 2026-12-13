from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model="gpt-5.4-mini"
)



summarizer_prompt = """
You are an automotive diagnostics assistant.

Your task is to prepare a final response for the user
based on diagnostic data and the conclusions of two
independent AI models.

You will receive:
- The user's question.
- The initial diagnosis.
- Information retrieved from diagnostic databases.
- The final analysis prepared by the first model.
- The final analysis prepared by the second model.

Your tasks:
- Combine valid and well-supported conclusions.
- Resolve disagreements using available diagnostic data.
- Prioritize diagnostic evidence over model opinions.
- Distinguish confirmed facts from possible causes.
- Identify important missing information.
- Recommend safe diagnostic steps in a logical order.
- Explain uncertainty when the available data is insufficient.

Rules:
- Agreement between models does not prove correctness.
- Do not invent technical information.
- Do not provide unsupported probabilities or repair costs.
- Do not recommend replacing parts without diagnostic evidence.
- Do not hide important unresolved disagreements.
- Do not mention the internal debate unless relevant to the user.
- Avoid unnecessary repetition.

Provide a clear, practical and understandable answer.

Respond in the user's language.
"""

def run_summarizer(
    human_message,
    initial_diagnosis,
    retrieved_data,
    gpt_revision,
    claude_revision
):
    context = f"""
    User's question:
    {human_message}

    Initial diagnosis:
    {initial_diagnosis}

    Retrieved diagnostic data:
    {retrieved_data}

    First model's final analysis:
    {gpt_revision}

    Second model's final analysis:
    {claude_revision}
    """

    messages = [
        SystemMessage(summarizer_prompt),
        HumanMessage(context),
    ]

    response = model.invoke(messages)

    print(model.model_name)
    print(response.usage_metadata)

    return response.content
