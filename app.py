# !pip install langchain-core langchain-ollama langchain-community

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# model load
llm = ChatOllama(model="exaone3.5:7.8b", temperature=0.7)

# prompt template setting
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. And you must translate the question into the korean."),
    ("user", "{input}")
])

# output parser setting
output_parser = StrOutputParser()

# chain setting
chain = prompt | llm | output_parser

# request
question = "Nothing. But also everything."
response = chain.invoke({"input": question})

# result
print(f"질문 : {question}")
print(f"답변 : {response}")
