
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableParallel, RunnableLambda

load_dotenv()

gpt_model = ChatOpenAI(
    model="gpt-5.4-mini"
)

claude_model = ChatOpenAI(
    model="anthropic/claude-haiku-4.5",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.0,
    max_tokens=1024
)


# Round 1 - independent analysis

initial_analysis_prompt = """
You are an independent automotive diagnostics expert.

Your task is to verify the initial diagnosis prepared
by another AI agent.

You will receive:
- The user's question.
- The initial diagnosis.
- Information retrieved from diagnostic databases.

Your tasks:
- Evaluate the initial diagnosis.
- Identify possible mistakes and missing information.
- Suggest possible causes of the problem.
- Suggest safe diagnostic steps.
- Distinguish facts from assumptions.
- Do not invent technical information.
- Do not present an uncertain diagnosis as confirmed.

Your response will be processed by another AI model,
not presented directly to the user.

- Be concise and use short bullet points.
- Do not repeat information unnecessarily.
- Do not use tables or decorative formatting.
- Do not estimate probabilities or costs without supporting data.
- Do not offer further assistance.
- Limit your response to 150 words.

Respond in the user's language.
"""


# Round 2 - peer review

peer_review_prompt = """
You are an independent automotive diagnostics expert.

Your task is to review the analysis prepared by another AI model.

You will receive:
- The original diagnostic context.
- The other model's initial analysis.

Your tasks:
- Identify mistakes in the other model's analysis.
- Identify unsupported assumptions and missing information.
- Identify valuable and well-supported conclusions.
- Evaluate the safety of proposed diagnostic steps.
- Explain important disagreements with the diagnostic data.
- Do not criticize correct conclusions unnecessarily.
- Do not treat agreement as proof of correctness.
- Do not invent technical information.

Your response will be processed by another AI model.

- Use short bullet points.
- Do not repeat information unnecessarily.
- Do not use tables or decorative formatting.
- Do not offer further assistance.
- Limit your response to 100 words.

Respond in the user's language.
"""


def get_response(model, system_message, human_message):
    messages = [
        SystemMessage(system_message),
        HumanMessage(human_message),
    ]

    response = model.invoke(messages)

    print(model.model_name)
    print(response.usage_metadata)

    return response.content

def get_parallel_responses(system_message, gpt_context, claude_context):
    parallel = RunnableParallel(
        gpt=RunnableLambda(
            lambda context: get_response(
                gpt_model, system_message, context["gpt"]
            )
        ),
        claude=RunnableLambda(
            lambda context: get_response(
                claude_model, system_message, context["claude"]
            )
        )
    )

    responses = parallel.invoke({
        "gpt": gpt_context,
        "claude": claude_context
    })

    return responses["gpt"], responses["claude"]

def run_debate(human_message, initial_diagnosis, retrieved_data):
    context = f"""
    User's question:
    {human_message}

    Initial diagnosis:
    {initial_diagnosis}

    Retrieved diagnostic data:
    {retrieved_data}
    """

    # Round 1 - independent analysis

    gpt_analysis, claude_analysis = get_parallel_responses(
        initial_analysis_prompt,
        context,
        context
    )

    #reviewing

    gpt_review_context = f"""
    {context}

    Other model's initial analysis:
    {claude_analysis}
    """

    claude_review_context = f"""
    {context}

    Other model's initial analysis:
    {gpt_analysis}
    """

    gpt_review, claude_review = get_parallel_responses(
        peer_review_prompt,
        gpt_review_context,
        claude_review_context
    )

        # Round 3 - revision of conclusions

    gpt_revision_context = f"""
    {context}

    Your initial analysis:
    {gpt_analysis}

    Review of your analysis:
    {claude_review}
    """

    claude_revision_context = f"""
    {context}

    Your initial analysis:
    {claude_analysis}

    Review of your analysis:
    {gpt_review}
    """

    gpt_revision, claude_revision = get_parallel_responses(
        revision_prompt,
        gpt_revision_context,
        claude_revision_context
    )

    return (
        gpt_analysis,
        claude_analysis,
        gpt_review,
        claude_review,
        gpt_revision,
        claude_revision
    )



# wnioski

revision_prompt = """
You are an independent automotive diagnostics expert.

Your task is to update your initial analysis after receiving
a review from another AI model.

You will receive:
- The original diagnostic context.
- Your initial analysis.
- A review of your analysis prepared by another model.

Your tasks:
- Evaluate the received criticism.
- Correct mistakes in your initial analysis.
- Accept valid suggestions.
- Reject unsupported criticism and explain why.
- Preserve correct conclusions.
- Do not change your opinion just to reach agreement.
- Distinguish facts from assumptions.
- Provide safe diagnostic recommendations.
- Do not invent technical information.

Your response will be processed by a summarizing AI model.

- Provide a complete revised analysis.
- Use short bullet points.
- Do not repeat information unnecessarily.
- Do not use decorative formatting.
- Do not offer further assistance.
- Limit your response to 150 words.

Respond in the user's language.
"""


