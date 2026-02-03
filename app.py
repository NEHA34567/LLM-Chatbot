import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

# --------------------------------------------------
# Streamlit page config
# --------------------------------------------------
st.set_page_config(
    page_title="OpenRouter Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 OpenRouter Chatbot")
st.caption("Powered by LLaMA 3 via OpenRouter")
st.divider()

# --------------------------------------------------
# Initialize OpenRouter LLM (OpenAI-compatible)
# --------------------------------------------------
llm = ChatOpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    model="meta-llama/llama-3-8b-instruct",
    temperature=0.7
)

# --------------------------------------------------
# Session state for chat history
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# Display chat history
# --------------------------------------------------
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

# --------------------------------------------------
# Chat input
# --------------------------------------------------
user_input = st.chat_input("Ask something...")

if user_input:
    # User message
    human_msg = HumanMessage(content=user_input)
    st.session_state.messages.append(human_msg)

    with st.chat_message("user"):
        st.write(user_input)

    # AI response
    try:
        with st.spinner("Thinking..."):
            response = llm.invoke(st.session_state.messages)

        ai_msg = AIMessage(content=response.content)
        st.session_state.messages.append(ai_msg)

        with st.chat_message("assistant"):
            st.write(response.content)

    except Exception as e:
        st.error(f"❌ Error: {e}")
