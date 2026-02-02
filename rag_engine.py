from operator import itemgetter
import streamlit as st
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

DB_PATH = "vectorstore/db_faiss"

def _format_docs_with_sources(docs):
    return "\n\n".join(
        f"[Source: Page {d.metadata.get('page', '?')}]\n{d.page_content}" 
        for d in docs
    )

@st.cache_resource
def build_chain():
    """Create a conversational retrieval chain compatible with LangChain 1.x."""
    embeddings = OpenAIEmbeddings()
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    llm = ChatOpenAI(model="gpt-5-mini", temperature=0)

    # --- Rephrase Chain (Unchanged) ---
    rephrase_system = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history."
    )
    
    rephrase_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", rephrase_system),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ]
    )

    rephrase_chain = rephrase_prompt | llm | StrOutputParser()

    def parse_question(input_dict):
        if input_dict.get("chat_history"):
            return rephrase_chain
        else:
            return input_dict["question"]

    # --- UPDATED: Main QA Chain ---
    # We added '{tutor_goal}' to the system prompt
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{tutor_goal}\n\nCONTEXT FROM DOCUMENTS:\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ]
    )

    base_chain = (
        RunnablePassthrough.assign(
            context=parse_question | retriever | _format_docs_with_sources
        )
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    histories = {}

    def get_history(session_id: str):
        if session_id not in histories:
            histories[session_id] = InMemoryChatMessageHistory()
        return histories[session_id]

    return RunnableWithMessageHistory(
        base_chain,
        get_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )
