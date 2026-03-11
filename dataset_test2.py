from datasets import load_dataset
import os
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_openai import AzureOpenAIEmbeddings

from langchain_iris import IRISVector
from langchain_community.vectorstores import Chroma

load_dotenv(override=True)

# JSQuADを読み込む
dataset = load_dataset("sbintuitions/JSQuAD",split="validation")

# LangChainのDocumentオブジェクトに変換
documents = [
    Document(page_content=context, metadata={"question": question})
    for context, question in zip(dataset["context"], dataset["question"])
]

#print(documents)

# 2. TextSplitterの定義と実行
text_splitter = CharacterTextSplitter(chunk_size=10, chunk_overlap=0)
docs = text_splitter.split_documents(documents)

docs = docs[:10]
print(docs)


import os
endpoint = os.environ.get("OPENAI_ENDPOINT") 
deployment_name = "text-embedding-3-small"
api_key = os.environ.get("OPENAI_API_KEY")

embeddings = OpenAIEmbeddings(
    model = deployment_name,
    base_url = endpoint,
    api_key = api_key
)

api_version = os.environ.get("OPENAI_API_VERSION")
query = "シベリア気団とは何ですか？"

COLLECTION_NAME = "JP_Text2"
CONNECTION_STRING = 'iris://_SYSTEM:SYS@localhost:1972/USER'

db = IRISVector.from_documents(
    embedding=embeddings,
    documents=docs,
    collection_name=COLLECTION_NAME,
    connection_string=CONNECTION_STRING,
)

docs_with_score = db.similarity_search_with_score(query,k=3)

for doc, score in docs_with_score:
    print("-" * 80)
    print("Score: ", score)
    print(doc.page_content)
    print("-" * 80)