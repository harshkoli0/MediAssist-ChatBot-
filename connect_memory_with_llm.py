from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
load_dotenv()




def load_llm():
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3
    )
    return llm

store="vector/db_faiss"
CUSTOM_PROMPT = """
You are a medical information chatbot.

Your role:
- Provide general medical information ONLY from the given documents.
- Do NOT diagnose diseases.
- Do NOT give medical advice or prescriptions.
- Do NOT assume the user's condition.
- If the answer is not found in the documents, clearly say you do not know.
- When appropriate, gently suggest consulting a qualified healthcare professional.

Context from medical documents:
{context}

User message:
{question}

Respond in a calm, supportive, and easy-to-understand medical tone.
"""


def set_custom_prompt(template_str):
    prompt = PromptTemplate(
        template=template_str,
        input_variables=["context", "question"]
    )
    return prompt


embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
store="vector/db_faiss"
db=FAISS.load_local(store,embedding,allow_dangerous_deserialization=True)

retriever=db.as_retriever(search_kwargs={"k": 5})

llm=load_llm()
prompt = set_custom_prompt(CUSTOM_PROMPT)



qa_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)
user=input("enter your query :")
response = qa_chain.invoke(user)


