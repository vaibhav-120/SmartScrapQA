import streamlit as st
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

encoder = HuggingFaceEmbeddings(
    model_name='all-MiniLM-L6-v2',
    model_kwargs={'device': 'cpu'} 
)

import final_output, re


def process(link):
    if not link or not link.startswith(("http://", "https://")):
        st.error("Please enter a valid URL starting with http:// or https://")
        return
    
    placeholder.text("Loading the Data.....")
    
    try:
        loader = WebBaseLoader(link)
        data = loader.load()
    except Exception as e:
        placeholder.text("")
        st.error(f"❌ Failed to load the URL. Error: {str(e)}")

    placeholder.text("Processing the Data.....")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", ","," "],
        chunk_size=1000
    )

    chunks = splitter.split_text(data[0].page_content)
    for i in range(len(chunks)):
        chunks[i] = re.sub('\n',' ',chunks[i])

    
    vectore_store = FAISS.from_texts(chunks,encoder)
    placeholder.text("Just Finishing up.....")

    retriever = vectore_store.as_retriever(search_kwargs={"k":3})
    placeholder.text("Data Processed Successfully")

    st.session_state.retriever = retriever
    st.session_state.last_processed_link = link




st.title("🔗 SmartScrapQA")

link = st.text_input("Enter the link here",key="link")
placeholder = st.empty()


if st.button("Process"):
    if ("last_processed_link" not in st.session_state) or (st.session_state.last_processed_link != link):
        process(link)
    else:
        st.info("ℹ️ This link has already been processed.")


question = st.text_input("Ask your question", key="question")

if st.button("Find answer"):
    if "retriever" not in st.session_state:
        st.error("❌ Please process the link first.")
    elif not question.strip():
        st.warning("⚠️ Please enter a question.")
    else:
        result = final_output.output(st.session_state.retriever, question)
        st.write(result)

