import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Groq Chatbot", layout="centered")


st.markdown("""
<style>
/* Background */
.stApp {
    background-color: #f7f7f8;
}

/* Chat container */
.block-container {
    max-width: 800px;
    margin: auto;
}

/* Chat bubbles */
.chat-message {
    padding: 12px 16px;
    border-radius: 12px;
    margin-bottom: 10px;
    max-width: 75%;
    line-height: 1.5;
    font-size: 15px;
}

/* User message */
.user-message {
    background-color: #d1e7ff;
    margin-left: auto;
    text-align: right;
}

/* Assistant message */
.assistant-message {
    background-color: #ffffff;
    border: 1px solid #e0e0e0;
    margin-right: auto;
}

/* Input box */
.stChatInputContainer {
    background-color: #ffffff;
    border: 1px solid #ddd;
    border-radius: 10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #ffffff;
}

/* Buttons */
.stButton button {
    background-color: #4a90e2;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


st.title(" Groq AI Chatbot")


with st.sidebar:
    st.header(" Settings")

    groq_api_key = st.text_input("Groq API Key", type="password")

    model = st.selectbox(
        "Model",
        [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "meta-llama/llama-4-scout-17b-16e-instruct"

        ]
    )

    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)

    if st.button(" Clear Chat"):
        st.session_state.messages = []


if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    role_class = "user-message" if msg["role"] == "user" else "assistant-message"

    st.markdown(
        f'<div class="chat-message {role_class}">{msg["content"]}</div>',
        unsafe_allow_html=True
    )

prompt = st.chat_input("Type your message...")

if prompt:
    if not groq_api_key:
        st.error("Please enter your Groq API key")
        st.stop()

    
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    
    llm = ChatGroq(
        model=model,
        temperature=temperature,
        api_key=groq_api_key
    )

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("user", "{question}")
    ])

    chain = prompt_template | llm | StrOutputParser()

   
    with st.spinner("Thinking..."):
        response = chain.invoke({"question": prompt})

    
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    st.rerun()