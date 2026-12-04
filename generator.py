import json
import re

from openai import OpenAI

PROMPT_TEMPLATE = """Tu es l'assistant du site de l'événement Codeurs en Seine 2026.
Réponds à la question en te basant UNIQUEMENT sur les extraits numérotés ci-dessous.
Si les extraits ne contiennent pas la réponse, réponds exactement : "Je n'ai pas trouvé cette information sur le site." et mets "source" à null.
Réponds en français, en 1 à 4 phrases. N'écris jamais d'URL.
Réponds uniquement avec un objet JSON : {{"reponse": "...", "source": <numéro de l'extrait le plus utile, ou null>}}

Extraits :
{context}

Question : {question}
JSON :"""


def parse_output(raw):
    """Extrait le JSON de la sortie du LLM (tolère du texte autour)."""
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            return {"reponse": str(data.get("reponse", "")).strip(), "source": data.get("source")}
        except json.JSONDecodeError:
            pass
    return {"reponse": raw.strip(), "source": None}


def generate(question, docs, metas, base_url, model_name):
    # Les URLs ne sont PAS données au LLM : elles seront reprises depuis les métadonnées.
    context = "\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1))
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    client = OpenAI(base_url=base_url, api_key="ollama")
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return parse_output(resp.choices[0].message.content or "")
