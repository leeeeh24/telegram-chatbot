import os
import asyncio
from typing import List, Dict, Any

from dotenv import load_dotenv
from flask import Flask, request, jsonify
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

from openai import OpenAI
from pinecone import Pinecone

from supabase_utils import log_interaction


app = Flask(__name__)
application = None
services = None


def get_env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    if value is None:
        return default
    return value


def build_system_prompt() -> str:
    default_prompt = (
        "You are a helpful FAQ assistant. Answer the user's question using the provided context. "
        "If the context is insufficient, answer succinctly based on your general knowledge, and state "
        '"Based on general guidance". Always be concise and precise.'
    )
    return get_env("SYSTEM_PROMPT", default_prompt)


class Services:
    def __init__(self) -> None:
        self.openai_client = OpenAI(api_key=get_env("OPENAI_API_KEY"))
        self.pinecone = Pinecone(api_key=get_env("PINECONE_API_KEY"))
        self.pinecone_index_name = get_env("PINECONE_INDEX", "faq-index")

    def ensure_pinecone_index(self) -> None:
        existing = {idx["name"] for idx in self.pinecone.list_indexes()}
        if self.pinecone_index_name not in existing:
            self.pinecone.create_index(
                name=self.pinecone_index_name,
                dimension=1536,
                metric="cosine",
                spec={"serverless": {"cloud": "aws", "region": get_env("PINECONE_ENVIRONMENT", "us-east-1")}},
            )

    def embed_text(self, text: str) -> List[float]:
        resp = self.openai_client.embeddings.create(
            input=text,
            model="text-embedding-3-small",
        )
        return resp.data[0].embedding

    def pinecone_query(self, embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        index = self.pinecone.Index(self.pinecone_index_name)
        result = index.query(vector=embedding, top_k=top_k, include_metadata=True)
        matches = result.get("matches", [])
        return matches

    def generate_answer(self, system_prompt: str, user_query: str, context_chunks: List[Dict[str, Any]]) -> str:
        context_texts = []
        for m in context_chunks:
            md = m.get("metadata", {})
            cat = md.get("category", "")
            scenario = md.get("scenario", "")
            response = md.get("response", "")
            text = md.get("text", response) or ""
            context_texts.append(f"Category: {cat}\nScenario: {scenario}\nAnswer: {text}")

        context_block = "\n\n".join(context_texts) if context_texts else ""
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "Question: "
                    + user_query
                    + ("\n\nRelevant FAQ context:\n" + context_block if context_block else "")
                ),
            },
        ]

        resp = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_first = update.effective_user.first_name if update.effective_user else "there"
    msg = (
        f"Hi {user_first}! I'm your FAQ assistant. Ask me anything.\n"
        "You can also upload a CSV/XLSX of FAQs to index (admins only)."
    )
    await update.message.reply_text(msg)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    user_id = str(update.effective_user.id) if update.effective_user else "unknown"
    text = update.message.text.strip()

    try:
        embedding = services.embed_text(text)
        matches = services.pinecone_query(embedding, top_k=5)
        system_prompt = build_system_prompt()
        answer = services.generate_answer(system_prompt, text, matches)
        await update.message.reply_text(answer)
        await asyncio.to_thread(
            log_interaction,
            user_id=user_id,
            query=text,
            response=answer,
            metadata={
                "match_scores": [float(m.get("score", 0.0)) for m in matches],
                "match_count": len(matches),
            },
        )
    except Exception as e:
        await update.message.reply_text("Sorry, I ran into an error. Please try again later.")
        await asyncio.to_thread(
            log_interaction,
            user_id=user_id,
            query=text,
            response=f"ERROR: {e}",
            metadata={"error": True},
        )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.post("/webhook")
def telegram_webhook():
    secret = get_env("WEBHOOK_SECRET", "")
    header_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if secret and header_secret != secret:
        return ("forbidden", 403)
    data = request.get_json(force=True, silent=True) or {}
    update = Update.de_json(data, application.bot)
    asyncio.run(application.process_update(update))
    return ("", 204)


def init_app():
    global application, services
    load_dotenv()
    token = get_env("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is required")
    services = Services()
    services.ensure_pinecone_index()
    application = ApplicationBuilder().token(token).build()
    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))


if __name__ == "__main__":
    init_app()
    port = int(get_env("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)


