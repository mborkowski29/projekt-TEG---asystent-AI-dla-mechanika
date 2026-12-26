from uuid import uuid4

import streamlit as st
import conversation_store as store

from ai.workflow import graph


MAX_CONVERSATIONS = 10


def create_conversation():
    thread_id = str(uuid4())

    store.save_conversation(thread_id, "Nowa rozmowa")
    st.session_state.thread_id = thread_id


def delete_conversation(thread_id):
    graph.checkpointer.delete_thread(thread_id)
    store.delete_conversation(thread_id)


def submit_message():
    if st.session_state.is_processing:
        return

    message = st.session_state.chat_prompt

    if not message or not message.strip():
        return

    st.session_state.pending_request = {
        "thread_id": st.session_state.thread_id,
        "message": message
    }

    st.session_state.is_processing = True


st.set_page_config(
    page_title="Asystent AI dla mechanika",
    initial_sidebar_state="expanded"
)

st.title("Asystent AI dla mechanika")


# Initialize application state
if "is_processing" not in st.session_state:
    st.session_state.is_processing = False

if "pending_request" not in st.session_state:
    st.session_state.pending_request = None


# Initialize and load conversations
store.initialize_database()

conversations = store.load_conversations()

if not conversations:
    create_conversation()
    conversations = store.load_conversations()


# Select conversation
if st.session_state.get("thread_id") not in conversations:
    st.session_state.thread_id = next(
        reversed(conversations)
    )

is_processing = st.session_state.is_processing


# Sidebar
with st.sidebar:
    st.header("Panel rozmów")

    st.caption(
        f"Rozmowy: {len(conversations)}"
        f"/{MAX_CONVERSATIONS}"
    )

    if is_processing:
        st.info("Poczekaj na zakończenie odpowiedzi.")

    if st.button(
        "➕ Nowa rozmowa",
        width="stretch",
        disabled=is_processing
    ) and not is_processing:

        if len(conversations) < MAX_CONVERSATIONS:
            create_conversation()
            st.rerun()

        else:
            st.warning(
                f"Osiągnięto limit {MAX_CONVERSATIONS} rozmów. "
                "Usuń jedną ze starszych rozmów, aby utworzyć nową."
            )

    st.divider()
    st.subheader("Historia rozmów")

    for thread_id, conversation in reversed(conversations.items()):
        col1, col2 = st.columns([4, 1])

        is_active = thread_id == st.session_state.thread_id

        with col1:
            if st.button(
                conversation["title"],
                key=f"open_{thread_id}",
                width="stretch",
                type="primary" if is_active else "secondary",
                disabled=is_processing
            ) and not is_processing:

                st.session_state.thread_id = thread_id
                st.rerun()

        with col2:
            if st.button(
                "🗑️",
                key=f"delete_{thread_id}",
                help="Usuń rozmowę",
                disabled=is_processing
            ) and not is_processing:

                delete_conversation(thread_id)
                st.rerun()

    st.divider()

    active_conversation = conversations[
        st.session_state.thread_id
    ]

    # Rename conversation
    with st.expander("Zmień nazwę rozmowy"):
        with st.form(
            key=f"rename_{st.session_state.thread_id}",
            enter_to_submit=False
        ):
            new_title = st.text_input(
                "Nazwa rozmowy",
                value=active_conversation["title"],
                disabled=is_processing
            )

            if st.form_submit_button(
                "Zapisz nazwę",
                width="stretch",
                disabled=is_processing
            ) and not is_processing:

                if new_title.strip():
                    store.rename_conversation(
                        st.session_state.thread_id,
                        new_title.strip()
                    )

                    st.rerun()

                else:
                    st.warning("Nazwa nie może być pusta.")


# LangGraph configuration
config = {
    "configurable": {
        "thread_id": st.session_state.thread_id
    }
}


# Load conversation history
state = graph.get_state(config)

messages = state.values.get("messages", [])


# Display conversation history
for message in messages:

    if message.type == "human":
        with st.chat_message("user"):
            st.markdown(message.content)

    elif message.type == "ai":
        with st.chat_message("assistant"):
            st.markdown(message.content)


# Display processing error
processing_error = st.session_state.pop(
    "processing_error", None
)

if processing_error:
    st.error(processing_error)


# User input
st.chat_input(
    "Opisz problem z samochodem...",
    key="chat_prompt",
    disabled=is_processing,
    on_submit=submit_message
)


# Process pending request
request = st.session_state.pending_request

if request:

    human_message = request["message"]
    thread_id = request["thread_id"]

    request_config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        with st.chat_message("user"):
            st.markdown(human_message)

        # Automatically name new conversations
        if not messages:
            if conversations[thread_id]["title"] == "Nowa rozmowa":
                store.rename_conversation(
                    thread_id,
                    human_message[:40]
                )

        # Run LangGraph
        with st.spinner("Trwa analiza zapytania..."):
            graph.invoke(
                {
                    "human_message": human_message,
                    "messages": [
                        {
                            "role": "user",
                            "content": human_message
                        }
                    ]
                },
                config=request_config
            )

    except Exception as error:
        print(f"Application error: {type(error).__name__}")

        st.session_state.processing_error = (
            "Nie udało się przetworzyć zapytania. "
            "Sprawdź połączenie internetowe "
            "lub spróbuj ponownie później."
        )

    finally:
        st.session_state.pending_request = None
        st.session_state.is_processing = False

    st.rerun()