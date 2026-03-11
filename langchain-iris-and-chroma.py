import os
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
#from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_openai import AzureOpenAIEmbeddings

from langchain_iris import IRISVector
from langchain_community.vectorstores import Chroma

#url = 'https://....../datasets.txt'
#loader = WebBaseLoader(url)

loader = TextLoader("jp.txt")
documents = loader.load()
# chunkは改行のみに依存させている。
text_splitter = CharacterTextSplitter(chunk_size=10, chunk_overlap=0)
docs = text_splitter.split_documents(documents)

docs = docs[:20]
#for doc in docs:
#    print("-" * 80)
#    print(doc.page_content)
#print(docs)

#import sys
#sys.exit()

CONNECTION_STRING = 'iris://_SYSTEM:SYS@localhost:1972/USER'

load_dotenv(override=True)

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

COLLECTION_NAME = "JP_Text_Test"

db = IRISVector.from_documents(
    embedding=embeddings,
    documents=docs,
    collection_name=COLLECTION_NAME,
    connection_string=CONNECTION_STRING,
)

query = "シベリア気団とは何ですか？"
docs_with_score = db.similarity_search_with_score(query,k=3)

for doc, score in docs_with_score:
    print("-" * 80)
    print("Score: ", score)
    print(doc.page_content)

print("*" * 80)

vectorstore = Chroma.from_documents(
        documents = docs,  
        embedding = embeddings,
        persist_directory="./chroma_db"
)
docs_with_score = vectorstore.similarity_search_with_score(query,k=3)

for doc, score in docs_with_score:
    print("-" * 80)
    print("Score: ", score)
    print(doc.page_content)
