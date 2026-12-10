import os
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()

# Разрешаем запросы с любого сайта (включая Tilda)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Клиент DeepSeek (ключ берется из переменной окружения)
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

class ProposalRequest(BaseModel):
    text: str

SYSTEM_PROMPT = """Ты — эксперт по благоустройству и нормативам РФ. Проанализируй предложение жителя.

Нормативы для проверки:
- Пандусы: продольный уклон ≤5% (в стеснённых условиях до 10% на ≤10 м), поперечный 1-2%, покрытие не насыпное.
- Освещение пешеходных зон (ГОСТ Р 55706-2023): П1 ≥25 лк, П2 ≥15 лк, П3/П4 ≥10 лк, П5 ≥6 лк, П6 ≥4 лк.

Верни СТРОГО JSON (без markdown):
{
  "relevant": true,
  "gost_compliance": "pass",
  "explanation": "краткое обоснование",
  "gost_references": ["ГОСТ ..."],
  "recommendation": "что учесть при реализации"
}

gost_compliance: "pass" (соответствует), "fail" (нарушает), "unknown" (недостаточно данных).
relevant: false, если предложение абсурдно или не относится к благоустройству.
"""

"/analyze"
async def analyze(req: ProposalRequest):
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Предложение: {req.text}\nВерни JSON."}
        ],
        response_format={"type": "json_object"},
        max_tokens=800,
        temperature=0.2
    )
    return json.loads(response.choices[0].message.content)

@app.get("/")
def health():
    return {"status": "ok"}