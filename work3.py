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
    ("system", "You are a helpful assistant. You must get most important sentence from the question."),
    ("user", "{input}")
])
prompt3 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. You must summary the question in academic perspective."),
    ("user", "{input}")
])

# 출력 파서 설정 (LLM의 출력을 문자열로 파싱)
output_parser = StrOutputParser()

# 체인 구성
chain1 = prompt1 | llm | output_parser
chain2 = prompt2 | llm | output_parser
chain3 = prompt3 | llm | output_parser

question = input(f"질문 : ")
response1 = chain1.invoke({"input": question})
response2 = chain2.invoke({"input": question})
response3 = chain3.invoke({"input": question})

print(f"답변_요약 : {response1}")
print(f"답변_핵심문장 : {response2}")
print(f"답변_학문적요약 : {response3}")
