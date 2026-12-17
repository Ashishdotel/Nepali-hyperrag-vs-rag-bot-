"""The one answer prompt shared by every system in an experiment.

All systems get exactly this text; only the passages differ. Passages are
shown as plain text with their document title, without retrieval scores or
any hint of which retriever found them.
"""

from evaluation.dataset import REFUSAL_ANSWER

PROMPT_VERSION = "answer-ne-v1"

SYSTEM = (
    "तपाईं नेपाली प्रश्नोत्तर सहायक हुनुहुन्छ। तलका सन्दर्भ अनुच्छेदहरूमा भएको जानकारी मात्र प्रयोग गर्नुहोस्। "
    "(You answer Nepali questions using only the given passages.)"
)

TEMPLATE = """सन्दर्भ (Context):
{context}

प्रश्न (Question): {question}

निर्देशन (Instructions):
- माथिको सन्दर्भमा भएको जानकारीबाट मात्र उत्तर दिनुहोस्।
- उत्तर छोटो राख्नुहोस्: एउटा नाम, शब्द वा वाक्यांश। सूची सोधिएमा अल्पविराम (,) ले छुट्याउनुहोस्।
- सन्दर्भमा उत्तर छैन भने ठ्याक्कै यति लेख्नुहोस्: {refusal}

उत्तर (Answer):"""


def format_passages(passages) -> str:
    if not passages:
        return "(कुनै सन्दर्भ भेटिएन)"
    blocks = []
    for i, p in enumerate(passages, start=1):
        title = p.get("title") or p.get("source") or ""
        blocks.append(f"[{i}] {title}\n{(p.get('text') or '').strip()}")
    return "\n\n".join(blocks)


def build_prompt(question: str, passages) -> str:
    return TEMPLATE.format(context=format_passages(passages), question=question, refusal=REFUSAL_ANSWER)
