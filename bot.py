import os
import asyncio
from datetime import datetime, timezone
from typing import List, Dict, Any

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

from openai import OpenAI
from pinecone import Pinecone

from supabase_utils import log_interaction


def load_env() -> None:
    load_dotenv()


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
        # Ensure index exists; create if missing with embedding dimension 1536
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
            model="gpt-4o-mini" if get_env("OPENAI_CHAT_MODEL") == "gpt-4o-mini" else "gpt-4o-mini",
            messages=messages,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()


services: Services | None = None


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_first = update.effective_user.first_name if update.effective_user else "there"
    msg = (
        f"Hi {user_first}! I'm your FAQ assistant. Ask me anything.\n"
        "You can also upload a CSV/XLSX of FAQs to index (admins only)."
    )
    await update.message.reply_text(msg)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    assert services is not None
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

        # Log to Supabase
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
        # Optionally log error to Supabase
        await asyncio.to_thread(
            log_interaction,
            user_id=user_id,
            query=text,
            response=f"ERROR: {e}",
            metadata={"error": True},
        )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Just log to console
    print(f"Error: {context.error}")


def run_polling(application) -> None:
    application.run_polling(close_loop=False)


def run_webhook(application) -> None:
    port = int(get_env("PORT", "8080"))
    token = get_env("TELEGRAM_BOT_TOKEN")
    path = get_env("WEBHOOK_PATH", f"/{token}")
    public_url = get_env("WEBHOOK_PUBLIC_URL", "")
    if not public_url:
        raise RuntimeError("WEBHOOK_PUBLIC_URL is required for webhook mode.")
    application.run_webhook(
        listen="0.0.0.0",
        port=port,
        url_path=path.lstrip("/"),
        webhook_url=public_url.rstrip("/") + path,
        close_loop=False,
    )


def main() -> None:
    global services
    load_env()

    telegram_token = get_env("TELEGRAM_BOT_TOKEN")
    if not telegram_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is required")

    services = Services()
    services.ensure_pinecone_index()

    application = ApplicationBuilder().token(telegram_token).build()

    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error_handler)

    mode = get_env("MODE", "polling").lower()
    if mode == "webhook":
        run_webhook(application)
    else:
        run_polling(application)


if __name__ == "__main__":
    main()


