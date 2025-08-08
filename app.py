import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.schema import HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# ----------------------
# STREAMLIT PAGE SETTINGS
# ----------------------
st.set_page_config(
    page_title="Avika Chatbot",
    layout="centered"
)

st.title("Avika Chatbot")
st.subheader("Built with Streamlit, LangChain & Groq (Free)")

# ----------------------
# SESSION STATE INIT
# ----------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "conversation" not in st.session_state:
    llm_groq = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama3-70b-8192",  # Free Groq model
        temperature=0.7
    )

    memory = ConversationBufferMemory(return_messages=True)

    st.session_state.conversation = ConversationChain(
        llm=llm_groq,
        memory=memory,
        verbose=False
    )

# ----------------------
# DISPLAY CHAT HISTORY
# ----------------------
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    else:
        with st.chat_message("assistant"):
            st.write(message.content)

# ----------------------
# CHAT INPUT HANDLING
# ----------------------
user_input = st.chat_input("Type your message here...")

if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.conversation.predict(input=user_input)
            st.write(response)

    st.session_state.chat_history.append(AIMessage(content=response))

# ----------------------
# SIDEBAR OPTIONS
# ----------------------
with st.sidebar:
    st.title("Options")

    if st.button("Clear Chat History"):
        st.session_state.chat_history = []

        llm_groq = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama3-70b-8192",
            temperature=0.7
        )

        memory = ConversationBufferMemory(return_messages=True)

        st.session_state.conversation = ConversationChain(
            llm=llm_groq,
            memory=memory,
            verbose=False
        )

        st.rerun()

    st.subheader("About")
    st.markdown("""
    **Avika Chatbot** is a conversational AI built using:
    - Streamlit (frontend)
    - LangChain (framework)
    - Groq LLaMA 3 (free large language model)
    """)
