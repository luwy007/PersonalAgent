"""
Agent 核心：检索本地资料 + 调用 Claude 生成答案
"""
import os
import anthropic
from rag.retriever import Retriever

SYSTEM_PROMPT = """你是一个企业内部知识助手。
你只能根据提供的【参考资料】来回答问题，不要编造资料中没有的信息。
如果资料中找不到答案，请明确告知用户"资料中未找到相关信息"，并建议联系相关负责人。
回答要简洁准确，使用中文。"""


class Agent:
    def __init__(self, db_dir: str = ".chromadb"):
        self.retriever = Retriever(db_dir=db_dir)
        self.llm = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def answer(self, question: str) -> str:
        """
        主流程：
        1. 用问题检索相关文档块
        2. 拼 Prompt 调 Claude
        3. 返回答案字符串
        """
        chunks = self.retriever.query(question, top_k=5)
        context = self.retriever.format_context(chunks)

        user_message = f"""请根据以下参考资料回答问题。

参考资料：
{context}

问题：{question}"""

        response = self.llm.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        answer = response.content[0].text

        # 附上来源，方便用户核查
        if chunks:
            sources = list(dict.fromkeys(c["source"] for c in chunks))  # 去重保序
            source_str = "、".join(sources)
            answer += f"\n\n📎 来源: {source_str}"

        return answer
