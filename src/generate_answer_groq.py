"""
src/generate_answer_groq.py — KANNADA ANSWER GENERATION VIA GROQ

Changes vs original:
  ✔ avg_quality param → tells LLM when context is OCR-noisy
  ✔ Stronger anti-hallucination prompt
  ✔ Kannada ratio check preserved
"""

import re
from groq import Groq
from dotenv import load_dotenv
from src.config import GROQ_API_KEY, GROQ_MODEL

load_dotenv()

if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY missing in .env")

client = Groq(api_key=GROQ_API_KEY)


def _kannada_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for c in text if '\u0C80' <= c <= '\u0CFF') / max(len(text), 1)


def clean_context(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if _kannada_ratio(line) > 0.15 or re.search(r"[A-Za-z]{5,}", line):
            lines.append(line)
    return "\n".join(lines).strip()


def build_prompt(question: str, context: str, avg_quality: float = 1.0) -> str:
    quality_note = ""
    if avg_quality < 0.5:
        quality_note = (
            "⚠️ ಗಮನಿಸಿ: ಈ context OCR ಮೂಲಕ ಸಂಗ್ರಹಿಸಲಾಗಿದೆ. "
            "ಕೆಲವು ಅಕ್ಷರ ತಪ್ಪಾಗಿರಬಹುದು — ಎಚ್ಚರಿಕೆಯಿಂದ ಓದಿ ಉತ್ತರಿಸಿ.\n"
        )

    return f"""ನೀವು ಕನ್ನಡ RAG ಸಹಾಯಕ.

{quality_note}⚠️ ಅತ್ಯಂತ ಮುಖ್ಯ ನಿಯಮಗಳು:
1. context ಹೊರಗಿನ ಮಾಹಿತಿ ಬಳಸಬೇಡಿ
2. ಊಹಿಸಬೇಡಿ (NO guessing)
3. context ನಲ್ಲಿ ಇಲ್ಲದಿದ್ದರೆ: "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ" ಎಂದು ಮಾತ್ರ ಹೇಳಿ
4. ಸರಳ ಮತ್ತು ಸ್ಪಷ್ಟ ಕನ್ನಡ ಬಳಸಿ
5. ಸಂಪೂರ್ಣ ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರ ನೀಡಿ

-------------------- CONTEXT --------------------
{context}
-------------------------------------------------

ಪ್ರಶ್ನೆ: {question}

👉 ಕನ್ನಡದಲ್ಲಿ ಸರಿಯಾದ ಉತ್ತರ ನೀಡಿ:"""


def generate_kannada_answer(question: str, context: str,
                             avg_quality: float = 1.0) -> str:
    question = (question or "").strip()
    context  = clean_context(context)

    if not question:
        return "ಪ್ರಶ್ನೆ ಖಾಲಿಯಾಗಿದೆ."
    if not context:
        return "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ"

    prompt = build_prompt(question, context, avg_quality)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict Kannada RAG assistant. "
                        "Answer ONLY from the provided context. "
                        "Never hallucinate. Output in Kannada."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_completion_tokens=1200,
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        print("❌ Groq error:", e)
        return "⚠️ ಉತ್ತರ ರಚಿಸುವಾಗ ಸಮಸ್ಯೆ ಉಂಟಾಯಿತು."

    if not answer:
        return "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ"

    answer = re.sub(r"\n{3,}", "\n\n", answer).strip()

    if _kannada_ratio(answer) < 0.1:
        return "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ"

    return answer