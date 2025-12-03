#!/usr/bin/env python3
"""
타로카드 상담사 CLI
LangChain + FAISS로 구현된 AI 타로 리더
"""
import streamlit as st
import json
import random
import faiss
from typing import List, Dict
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# ---------------------------------------------------------
# Streamlit UI 설정
# ---------------------------------------------------------
st.set_page_config(page_title="타로카드 상담사 챗봇", layout="wide")
st.title("🔮타로카드 상담상담🔮")


class TarotApp:
    def __init__(self):
        self.vector_store = None
        self.all_cards = []
        self.chat_history = []
        self.model = None
        self.agent = None

    def load_tarot_data(self):
        """타로카드 데이터 로드 및 임베딩"""
        try:
            with st.spinner("📚 타로카드 데이터 로딩 중..."):
                # JSON 파일 로드
                with open("tarot-images.json", "r", encoding="utf-8") as f:
                    tarot_data = json.load(f)

                self.all_cards = tarot_data["cards"]

            # Document 객체 생성
                documents = []
                for card in self.all_cards:
                    card_text = f"""
타로카드: {card['name']}
번호: {card['number']}
아르카나: {card['arcana']}
슈트: {card.get('suit', 'N/A')}

키워드: {', '.join(card.get('keywords', []))}

긍정적 의미 (Light):
{chr(10).join('- ' + meaning for meaning in card.get('meanings', {}).get('light', []))}

부정적 의미 (Shadow):
{chr(10).join('- ' + meaning for meaning in card.get('meanings', {}).get('shadow', []))}

운세:
{chr(10).join('- ' + fortune for fortune in card.get('fortune_telling', []))}

원형: {card.get('Archetype', 'N/A')}
신화/영적 의미: {card.get('Mythical/Spiritual', 'N/A')}

질문 가이드:
{chr(10).join('- ' + q for q in card.get('Questions to Ask', []))}
"""

                    doc = Document(
                        page_content=card_text,
                        metadata={
                            "name": card['name'],
                            "number": card['number'],
                            "arcana": card['arcana'],
                            "img": card.get('img', ''),
                            "keywords": card.get('keywords', [])
                        }
                    )
                    documents.append(doc)

            # 임베딩 및 벡터스토어 생성
                class InstructEmbeddings(OllamaEmbeddings):

                    def embed_documents(self, texts: List[str]) -> List[List[float]]:
                        """Embed documents with proper instruction"""
                        # Add instruction prefix for documents
                        instructed_texts = [
                            f"Represent this sentence for retrieval: {text}" for text in texts]
                        return super().embed_documents(instructed_texts)

                    def embed_query(self, text: str) -> List[float]:
                        """Embed query with proper instruction"""
                        # Add instruction prefix for queries
                        instructed_text = f"Represent this sentence for retrieval: {text}"
                        return super().embed_documents([instructed_text])[0]
                embeddings = InstructEmbeddings(
                    model="jeffh/intfloat-multilingual-e5-large-instruct:q8_0"
                )

                embedding_dim = len(embeddings.embed_query("테스트"))
                index = faiss.IndexFlatL2(embedding_dim)

                self.vector_store = FAISS(
                    embedding_function=embeddings,
                    index=index,
                    docstore=InMemoryDocstore(),
                    index_to_docstore_id={},
                )

            st.success(f"✅ {len(self.all_cards)}장의 타로카드 로드 완료!")

        except FileNotFoundError:
            st.error("❌ tarot-images.json 파일을 찾을 수 없습니다.")
            raise
        except Exception as e:
            st.error(f"❌ 데이터 로딩 중 오류 발생: {e}")
            raise

    def setup_agent(self):
        """LangChain 에이전트 설정"""

        # Tool 정의
        @tool(response_format="content_and_artifact")
        def retrieve_card_meaning(query: str):
            """타로카드의 의미를 검색합니다."""
            retrieved_docs = self.vector_store.similarity_search(query, k=3)
            formatted_docs = []
            for i, doc in enumerate(retrieved_docs, 1):
                card_name = doc.metadata.get("name", "Unknown")
                formatted_text = (
                    f"\n{'='*70}\n"
                    f"🔮 **{card_name}**\n"
                    f"{'-'*70}\n"
                    f"{doc.page_content.strip()}\n"
                )
                formatted_docs.append(formatted_text)
            pretty_output = "\n".join(formatted_docs)
            return pretty_output, retrieved_docs

        # 모델 생성
        self.model = ChatOllama(model="llama3.1:8b")
        tools = [retrieve_card_meaning]

        # 에이전트 생성
        self.agent = create_react_agent(self.model, tools)

    def draw_cards(self, num_cards: int) -> List[Dict]:
        """랜덤하게 카드 뽑기"""
        return random.sample(self.all_cards, num_cards)

    def display_card(self, card: Dict, index: int = None):
        """카드 정보 표시"""
        if index is not None:
            st.markdown(f"\n📇 카드 {index + 1}")
        else:
            st.markdown(f"\n📇 뽑힌 카드")
        st.markdown("-" * 50)
        st.markdown(f"이름: {card['name']}")
        st.markdown(f"번호: {card['number']}")
        st.markdown(f"아르카나: {card['arcana']}")
        keywords = card.get('keywords', [])[:3]
        if keywords:
            st.markdown(f"키워드: {', '.join(keywords)}")
        st.markdown()

    def perform_reading(self, question: str, cards: List[Dict]) -> str:
        """타로 리딩 수행"""
        st.markdown("\n🔮 카드를 해석하는 중...\n")

        # 뽑힌 카드 정보 구성
        cards_info = "\n\n".join([
            f"카드 {i+1}: {card['name']} - {', '.join(card.get('keywords', []))}"
            for i, card in enumerate(cards)
        ])

        system_prompt = """
        당신은 경험 많은 타로카드 리더입니다.
        사용자가 뽑은 타로카드를 바탕으로 질문에 대한 통찰력 있는 답변을 제공합니다.
        카드의 의미를 설명할 때는 긍정적, 부정적 측면을 모두 고려하며, 사용자의 상황에 맞게 해석해주세요.
        답변은 따뜻하고 공감적인 톤으로 작성하되, 명확하고 구체적으로 전달하세요.
        """

        reading_prompt = f"""사용자의 질문: {question}
        뽑힌 카드:{cards_info}
        위 카드들에 대한 자세한 정보를 검색한 후, 사용자의 질문에 대해 타로 리딩을 제공해주세요.
        각 카드의 의미를 설명하고, 질문과 연관지어 해석해주세요.
        """

        context_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": reading_prompt}
        ]

        # 스트리밍 방식으로 응답 생성
        response_text = ""
        for event in self.agent.stream(
            {"messages": context_messages},
            stream_mode="values",
        ):
            msg = event["messages"][-1]
            if hasattr(msg, "type") and msg.type == "ai":
                # 새로운 내용만 출력
                response_text = msg.content
                st.markdown(response_text)
        return response_text

    """리딩 히스토리 표시"""

    def show_history(self):
        if st.session_state.chat_history:
            st.markdown("\n" + "=" * 70)
            st.markdown("📜 리딩 히스토리")
            st.markdown("=" * 70)

            for i, history in enumerate(st.session_state.chat_history, 1):
                st.markdown(f"\n🔮 리딩 #{i}")
                st.markdown("-" * 70)
                st.markdown(f"질문: {history['question']}")
                st.markdown(f"\n뽑힌 카드:")
                for j, card in enumerate(history['cards'], 1):
                    st.markdown(
                        f"  {j}. {card['name']} - {', '.join(card.get('keywords', [])[:3])}")
                st.markdown(f"\n리딩 결과:")
                st.markdown(history['reading'])
                st.markdown("-" * 70)
        else:
            st.markdown("\n📜 아직 리딩 기록이 없습니다.\n")


def main():
    """메인 함수"""
    # CLI 실행
    app = TarotApp()
    # 데이터 로드 및 에이전트 설정
    app.load_tarot_data()
    app.setup_agent()

    # 세션 상태 초기화
    if "step" not in st.session_state:
        st.session_state.step = 0  # 0: 질문 입력, 1: 카드 선택, 2: 카드 결과, 3: 리딩 완료
    if "question" not in st.session_state:
        st.session_state.question = ""
    if "num_cards" not in st.session_state:
        st.session_state.num_cards = 1
    if "drawn_cards" not in st.session_state:
        st.session_state.drawn_cards = None
    if "reading_result" not in st.session_state:
        st.session_state.reading_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    menu = st.radio(
        "메뉴 선택", ["1️⃣ 새로운 질문", "2️⃣ 히스토리 보기", "3️⃣ 종료"], horizontal=True)

    if menu.startswith("1"):
        if st.session_state.step == 0:
            # Step 1: 질문 입력
            st.subheader("💭 질문 입력")
            st.session_state.question = st.text_input(
                "고민이나 질문을 입력하세요:", value=st.session_state.question
            )

            if st.button("다음 단계 ▶️"):
                if not st.session_state.question.strip():
                    st.warning("❌ 질문을 입력해주세요.")
                else:
                    app.load_tarot_data()
                    app.setup_agent()
                    st.session_state.step = 1
                    st.rerun()

        elif st.session_state.step == 1:
            # Step 2: 카드 장수 선택 및 뽑기
            st.subheader("🎴 카드 선택")
            st.session_state.num_cards = st.radio(
                "몇 장을 뽑으시겠습니까?", [1, 3], index=0, horizontal=True
            )

            if st.button("🔮 카드 뽑기"):
                st.session_state.drawn_cards = app.draw_cards(
                    st.session_state.num_cards)
                st.session_state.step = 2
                st.rerun()

        elif st.session_state.step == 2:
            # Step 3: 카드 표시
            st.subheader("✨ 뽑힌 카드")
            for i, card in enumerate(st.session_state.drawn_cards):
                st.markdown(
                    f"**{i+1}. {card['name']}** — {', '.join(card.get('keywords', [])[:3])}")
            if st.button("🪄 리딩 시작"):
                st.session_state.reading_result = app.perform_reading(
                    st.session_state.question, st.session_state.drawn_cards
                )
                st.session_state.chat_history.append({
                    "question": st.session_state.question,
                    "cards": st.session_state.drawn_cards,
                    "reading": st.session_state.reading_result
                })
                st.session_state.step = 3
                st.rerun()

        elif st.session_state.step == 3:
            # Step 4: 리딩 결과
            st.subheader("🔮 리딩 결과")
            st.markdown(st.session_state.reading_result)
            if st.button("🔁 새로운 질문하기"):
                st.session_state.step = 0
                st.session_state.question = ""
                st.session_state.drawn_cards = None
                st.session_state.reading_result = None
                st.rerun()

    elif menu.startswith("2"):
        st.subheader("📜 리딩 히스토리")
        if not st.session_state.chat_history:
            st.info("아직 리딩 기록이 없습니다.")
        else:
            for i, h in enumerate(st.session_state.chat_history):
                st.markdown(f"### #{i+1} — {h['question']}")
                for c in h["cards"]:
                    st.markdown(
                        f"- {c['name']} ({', '.join(c.get('keywords', [])[:3])})")
                st.markdown(f"🪄 {h['reading']}")
                st.markdown("---")

    elif menu.startswith("3"):
        st.info("🔮 타로카드 상담사를 종료합니다. 감사합니다!")


if __name__ == "__main__":
    main()
