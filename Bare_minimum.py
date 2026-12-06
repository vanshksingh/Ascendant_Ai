import streamlit as st
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

st.toast("Using Qwen 2.5")
model = ChatOllama(model="qwen2.5:1.5b-instruct")

chat_history = []  # Store the chat history


@tool
def converse(input: str) -> str:
    """Provide a natural language response using the user input."""
    bar.progress(40)
    result = model.invoke(input)
    return result.content if hasattr(result, "content") else str(result)


tools = [converse]
tool_map = {t.name: t for t in tools}

system_prompt = (
    "You answer questions with simple answers and no funny stuff. "
    "Use the available tools when appropriate."
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)


def run_tool_or_reply(ai_msg) -> str:
    """Execute the first requested tool call, or return the model's direct text."""
    if getattr(ai_msg, "tool_calls", None):
        call = ai_msg.tool_calls[0]
        chosen_tool = tool_map.get(call["name"])
        if chosen_tool is not None:
            return str(chosen_tool.invoke(call["args"]))
    return ai_msg.content if hasattr(ai_msg, "content") else str(ai_msg)


# The main chain: a chat model with natively bound tools.
chain = prompt | model.bind_tools(tools) | run_tool_or_reply





# Set up message history.
msgs = StreamlitChatMessageHistory(key="langchain_messages")
if len(msgs.messages) == 0:
    msgs.add_ai_message("From calculations to image generation, data analysis to task prioritization, I'm here to assist. Always on, always learning. How can I help you today?")

# Set the page title.
st.title("Ascendant Ai")

# Render the chat history.
for msg in msgs.messages:
    st.chat_message(msg.type).write(msg.content)

# React to user input
if input := st.chat_input("What is up?"):

    if input == "/clear":
        #print("Chat history cleared.")
        st.chat_message("assistant").write("Chat history cleared.")
        st.toast("Data Cleared")

    else:
        # Display user input and save to message history.
        st.chat_message("user").write(input)
        msgs.add_user_message(input)

        # Invoke chain to get response.
        bar = st.progress(0)
        response = chain.invoke({"input": input, "chat_history": chat_history})
        chat_history.append(HumanMessage(content=input))
        chat_history.append(AIMessage(content=response))
        bar.progress(90)

        # Display AI assistant response and save to message history.
        st.chat_message("assistant").write(str(response))
        msgs.add_ai_message(response)

        bar.progress(100)

        # Ensure the model retains context
        #msgs.add_ai_message(model.invoke(input))
