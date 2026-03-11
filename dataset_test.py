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

# 以下、重複排除
# 2. Pandas DataFrameに変換
df = dataset.to_pandas()
df_unique = df.drop_duplicates(subset=['context'])

# 4. Datasets Datasetオブジェクトに戻す
from datasets import Dataset
unique_dataset = Dataset.from_pandas(df_unique)

# datasetをlangchainのDocumentに変換する
docs = []
for item in unique_dataset:
    doc = Document(
        page_content=item['context'],
        #metadata={
        #    'question': item['question'],
        #    'answers': item['answers'],
        #    'source': 'jp.txt'
        #}
    )
    docs.append(doc)

docs = docs[:10]
print(docs)
#for doc in docs:
#    print("-" * 80)
#    print(doc.page_content)

import sys
#sys.exit()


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

COLLECTION_NAME = "JP_Text"
CONNECTION_STRING = 'iris://_SYSTEM:SYS@localhost:1972/USER'

# Exception during reset or similarが発生する。ChatGPTによるとIRISのsqlalchemy固有の問題で、無視できるらしい。
#さらに IRIS 特有の問題
#sqlalchemy-iris はまだ成熟途中で、
#rollback時の例外が suppress されない場合があります。
#接続プールの管理の仕方に問題がある？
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