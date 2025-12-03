from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 모델 로드
llm = ChatOllama(model="exaone3.5:7.8b", temperature=0.7)

# 프롬프트 템플릿 설정 (선택 사항이지만 권장)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant and counselor for students. If you get a question, summary it first. And then suggest a proper answer to the question. If student's question is negative, you must cheer student."),
    ("user", "{input}")
])

# 출력 파서 설정 (LLM의 출력을 문자열로 파싱)
output_parser = StrOutputParser()

# 체인 구성
chain = prompt | llm | output_parser

# request
question = input(f"질문 : ")
response = chain.invoke({"input": question})

# result
print(f"질문 : {question}")
print(f"답변 : {response}")
