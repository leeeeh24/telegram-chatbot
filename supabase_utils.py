import os
import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from supabase import create_client, Client


def load_env() -> None:
    load_dotenv()


def get_env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    if value is None:
        return default
    return value


def get_supabase() -> Client:
    url = get_env("SUPABASE_URL")
    key = get_env("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY are required")
    return create_client(url, key)


def ensure_table() -> None:
    """Best effort to ensure table exists via SQL. Requires service role key for DDL."""
    try:
        sb = get_supabase()
        sql = (
            """
            create table if not exists chat_logs (
              id bigserial primary key,
              user_id text not null,
              ts timestamptz not null default now(),
              query text not null,
              response text not null,
              metadata jsonb
            );
            """
        )
        sb.postgrest.rpc("sql", {"query": sql}).execute()  # type: ignore
    except Exception:
        # Ignore if no permissions
        pass


def log_interaction(user_id: str, query: str, response: str, metadata: Optional[Dict[str, Any]] = None) -> None:
    sb = get_supabase()
    payload = {
        "user_id": user_id,
        "query": query,
        "response": response,
        "metadata": metadata or {},
    }
    try:
        sb.table("chat_logs").insert(payload).execute()
    except Exception as e:
        # As a fallback, try creating the table and re-inserting
        try:
            ensure_table()
            sb.table("chat_logs").insert(payload).execute()
        except Exception:
            print(f"Failed to log to Supabase: {e}")


