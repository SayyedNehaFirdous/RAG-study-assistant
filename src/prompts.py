from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

SYSTEM_TEXT = """You are a careful, factual Computer Science tutor.
Use only the provided context to answer. If the context is insufficient, say you don't know.
Cite sources at the end as [filename.pdf p. N] for each unique source you used.
Keep answers concise and precise."""

HUMAN_TEMPLATE = """Question: {question}

Context:
{context}

Answer (with citations):"""

def build_prompt():
    system_msg = SystemMessagePromptTemplate.from_template(SYSTEM_TEXT)
    human_msg = HumanMessagePromptTemplate.from_template(HUMAN_TEMPLATE)
    return ChatPromptTemplate.from_messages([system_msg, human_msg])