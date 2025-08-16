from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="meta-llama/Llama-3.3-70B-Instruct",task="text-generation")
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template='''
    You are a helful assistant
    Answer only from the provided context. If the content is insuffient, just say you don't know.
    Context : {context}
    Question : {question}
    ''',
    input_variables=["context","question"]
)

parser = StrOutputParser()

def format_docs(docs):
    context_text = "\n\n".join(doc.page_content for doc in docs)
    return context_text


def output(retriever,question):
    parallel_chain = RunnableParallel({
        "context" : retriever | RunnableLambda(format_docs),
        "question" : RunnablePassthrough()
    })
    chain = parallel_chain | prompt | model | parser

    result = chain.invoke(question)
    return result