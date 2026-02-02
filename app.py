import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


load_dotenv()


st.set_page_config(
    page_title="🩺 Medical PDF Chatbot",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Medical Information Chatbot")
st.caption(
    "This chatbot provides general medical information based only on uploaded documents. "
    "It does NOT diagnose or provide medical advice."
)


with st.sidebar:
    st.header("⚠️ Medical Disclaimer")
    st.warning(
        "This chatbot is for educational purposes only.\n\n"
        "It does NOT diagnose medical conditions, prescribe treatment, "
        "or replace consultation with a qualified healthcare professional."
    )

    st.markdown("---")
    st.header("⚙️ Settings")
    k = st.slider("Documents to retrieve (k)", 1, 10, 5)
    temperature = st.slider("Model temperature", 0.0, 1.0, 0.3)


@st.cache_resource
def load_llm(temp):
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=temp
    )


@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(
        "vector/db_faiss",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db



CUSTOM_PROMPT = """
You are a medical information chatbot.

Rules:
- Use ONLY the information provided in the medical documents.
- Do NOT diagnose diseases.
- Do NOT give medical advice or prescriptions.
- Do NOT assume the user's condition.
- If the answer is not found in the documents, clearly say you do not know.
- When appropriate, encourage consulting a healthcare professional.

Context:
{context}

User message:
{question}

Respond in a calm, supportive, and easy-to-understand medical tone.
"""

prompt = PromptTemplate(
    template=CUSTOM_PROMPT,
    input_variables=["context", "question"]
)


llm = load_llm(temperature)
db = load_vectorstore()
retriever = db.as_retriever(search_kwargs={"k": k})

qa_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)


if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input("Describe your symptoms or ask a medical question...")

if user_input:
    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching medical documents..."):
            response = qa_chain.invoke(user_input)
            answer = response.content

        st.markdown(answer)

    # Save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
