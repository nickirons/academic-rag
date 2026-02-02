from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from PyPDF2 import PdfReader

class ConceptList(BaseModel):
    concepts: list[str] = Field(description="List of 5-10 core technical concepts found in the text.")

def extract_concepts_from_text(text):
    # Cap text to save tokens
    text = text[:15000]

    model = ChatOpenAI(model="gpt-5-mini", temperature=0)
    parser = JsonOutputParser(pydantic_object=ConceptList)

    prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert curriculum designer.\n\n"
        "Goal: Create a UI progress checklist with ONLY 4–8 concepts (tabs).\n\n"
        "NON-NEGOTIABLE UI BUDGET:\n"
        "- Output MUST contain between 4 and 8 concepts total.\n"
        "- If you find more than 8 themes, you MUST merge them into broader buckets until <= 8.\n"
        "- If you find fewer than 4, you MUST generalize upward until >= 4.\n\n"
        "Hard label rules:\n"
        "- Each concept label is 1–4 words.\n"
        "- No definitions, no examples, no numbers, no parentheses, no colons.\n"
        "- Never include admin/logistics/policies.\n\n"
        "PROCESS (follow exactly):\n"
        "1) Identify ALL major themes in the notes (can be many).\n"
        "2) Cluster/merge those themes into 4–8 broad buckets that can organize the entire material.\n"
        "3) Choose short umbrella labels for those buckets (1–4 words).\n"
        "4) Output ONLY the final 4–8 umbrella labels.\n\n"
        "Clustering heuristics (domain-agnostic):\n"
        "- Specific instances/examples/tools -> merge into the broader idea they serve.\n"
        "- Steps/algorithms/mechanisms -> merge into the parent method/system.\n"
        "- Subtypes -> merge into their category.\n"
        "- If two items could be taught under the same UI tab, they MUST be merged.\n\n"
        "Final self-check before output:\n"
        "- Count concepts: must be 4–8.\n"
        "- If >8: merge the closest ones until <=8.\n"
        "- Ensure every label meets the label rules.\n\n"
        "Return ONLY JSON: {{\"concepts\": [\"...\"]}}"
    ),
    ("human", "{text}"),
])
    chain = prompt | model | parser
    return chain.invoke({"text": text})