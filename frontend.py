from uuid import uuid4
import streamlit as st
from ai.workflow import graph

MAX_CONVERSATIONS = 10

def create_conversation():
    thread_id = str(uuid4())
    st.session_state.conversations[thread_id] = {
        "title": "Nowa rozmowa",
        "messages": []
    }
    st.session_state.thread_id = thread_id


def delete_conversation(thread_id):
    graph.checkpointer.delete_thread(thread_id)
    del st.session_state.conversations[thread_id]
    if not st.session_state.conversations:
        create_conversation()
    elif st.session_state.thread_id == thread_id:
        st.session_state.thread_id = next(
            reversed(st.session_state.conversations)
        )


st.set_page_config(
    page_title="Asystent AI dla mechanika",
    initial_sidebar_state="expanded"
)

st.title("Asystent AI dla mechanika")


if "conversations" not in st.session_state:
    st.session_state.conversations = {}
    create_conversation()


with st.sidebar:
    st.header("Panel rozmów")
    st.caption(
        f"Rozmowy: {len(st.session_state.conversations)}"
        f"/{MAX_CONVERSATIONS}"
    )

    if st.button("➕ Nowa rozmowa", width="stretch"):
        if len(st.session_state.conversations) < MAX_CONVERSATIONS:
            create_conversation()
            st.rerun()
        else:
            st.warning(
                f"Osiągnięto limit {MAX_CONVERSATIONS} rozmów. "
                "Usuń jedną ze starszych rozmów, aby utworzyć nową."
            )

    st.divider()
    st.subheader("Historia rozmów")

    for thread_id, conversation in reversed(
        st.session_state.conversations.items()
    ):
        col1, col2 = st.columns([4, 1])
        is_active = thread_id == st.session_state.thread_id

        with col1:
            if st.button(
                conversation["title"],
                key=f"open_{thread_id}",
                width="stretch",
                type="primary" if is_active else "secondary"
            ):
                st.session_state.thread_id = thread_id
                st.rerun()

        with col2:
            if st.button(
                "🗑️",
                key=f"delete_{thread_id}",
                help="Usuń rozmowę"
            ):
                delete_conversation(thread_id)
                st.rerun()

    st.divider()

    active_conversation = st.session_state.conversations[
        st.session_state.thread_id
    ]

    with st.expander("Zmień nazwę rozmowy"):
        with st.form(
            key=f"rename_{st.session_state.thread_id}",
            enter_to_submit=False
        ):
            new_title = st.text_input(
                "Nazwa rozmowy",
                value=active_conversation["title"]
            )
            if st.form_submit_button(
                "Zapisz nazwę",
                width="stretch"
            ):
                if new_title.strip():
                    active_conversation["title"] = new_title.strip()
                    st.rerun()

                else:
                    st.warning("Nazwa nie może być pusta.")


current_conversation = st.session_state.conversations[
    st.session_state.thread_id
]

messages = current_conversation["messages"]

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


human_message = st.chat_input(
    "Opisz problem z samochodem..."
)

if human_message:

    with st.chat_message("user"):
        st.markdown(human_message)

    messages.append({
        "role": "user",
        "content": human_message
    })

    if len(messages) == 1:
        if current_conversation["title"] == "Nowa rozmowa":
            current_conversation["title"] = human_message[:40]

    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }

    with st.spinner("Trwa analiza zapytania..."):
        result = graph.invoke(
            {
                "human_message": human_message,
                "messages": [
                    {
                        "role": "user",
                        "content": human_message
                    }
                ]
            },
            config=config
        )

    response = result["response"]

    with st.chat_message("assistant"):
        st.markdown(response)

    messages.append({
        "role": "assistant",
        "content": response
    })
    st.rerun()