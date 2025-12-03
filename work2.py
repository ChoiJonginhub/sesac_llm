from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 모델 로드
llm = ChatOllama(model="exaone3.5:7.8b", temperature=0.7)

# 프롬프트 템플릿 설정 (선택 사항이지만 권장)
prompt1 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. You must summary the question."),
    ("user", "{input}")
])

prompt2 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. You must get main keywords from the question and explain it."),
    ("user", "{input}")
])

# 출력 파서 설정 (LLM의 출력을 문자열로 파싱)
output_parser = StrOutputParser()

# 체인 구성
chain1 = prompt1 | llm | output_parser
chain2 = prompt2 | llm | output_parser

# request
question = input(f"질문 : ")
response = chain1.invoke({"input": question})
response2 = chain2.invoke({"input": response})

print(f"답변 : {response2}")
