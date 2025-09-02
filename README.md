# telegram-chatbot

A Telegram chatbot that uses OpenAI for embeddings and responses, Pinecone for FAQ retrieval, and Supabase for logging. Works in local polling mode and webhook mode (for Railway).

## Features
- /start command with welcome message
- Embed user query, search Pinecone, then answer with OpenAI (gpt-4o-mini)
- Logs interactions to Supabase `chat_logs`
- Index FAQs from CSV/XLSX (columns: category, scenario, response)
- Local polling and webhook support

## Requirements
- Python 3.10+
- Accounts/keys: Telegram Bot, OpenAI, Pinecone, Supabase

## Setup
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env  # then fill values
```

Required env vars:
- TELEGRAM_BOT_TOKEN
- OPENAI_API_KEY
- PINECONE_API_KEY
- PINECONE_ENVIRONMENT (e.g., us-east-1)
- SUPABASE_URL
- SUPABASE_KEY
- (optional) PINECONE_INDEX (default: faq-index)
- (optional) MODE=polling|webhook (default: polling)
- (webhook) WEBHOOK_PUBLIC_URL (Railway URL) and optional WEBHOOK_PATH

## Run locally (polling)
```bash
python bot.py
```

## Webhook (Railway)
- Ensure `Procfile` exists with `web: python bot.py`
- Set env vars in Railway dashboard
- Set `MODE=webhook`, `WEBHOOK_PUBLIC_URL=https://<your-railway>.up.railway.app`
- Deploy: connect GitHub repo in Railway; it will install and start the web process

## Index FAQs
```bash
python index_to_pinecone.py --file path/to/faqs.csv --index faq-index
```
CSV/XLSX must have columns: `category, scenario, response`.

## Supabase Table
Create table `chat_logs` with columns:
- id (bigint, PK, auto)
- user_id (text)
- ts (timestamptz, default now())
- query (text)
- response (text)
- metadata (jsonb)

You can also run the bot; it will attempt to insert and will print an error if table missing.

## Notes
- Models: embeddings `text-embedding-3-small`, chat `gpt-4o-mini`
- Rate limits: code has basic error handling; consider exponential backoff for scale

