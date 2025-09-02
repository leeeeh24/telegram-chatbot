import os
import uuid
from typing import List, Dict

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone


def load_env() -> None:
    load_dotenv()


def get_env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    if value is None:
        return default
    return value


def read_faqs(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    expected = {"category", "scenario", "response"}
    missing = expected - set(df.columns.str.lower())
    if missing:
        raise ValueError(f"Input file must contain columns: {expected}")
    # Normalize columns
    cols = {c: c.lower() for c in df.columns}
    df = df.rename(columns=cols)
    return df[["category", "scenario", "response"]].fillna("")


def ensure_index(pinecone_client: Pinecone, index_name: str, environment: str) -> None:
    existing = {idx["name"] for idx in pinecone_client.list_indexes()}
    if index_name not in existing:
        pinecone_client.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine",
            spec={"serverless": {"cloud": "aws", "region": environment}},
        )


def chunk_rows(df: pd.DataFrame) -> List[Dict]:
    # For now, one chunk per row
    records = []
    for _, row in df.iterrows():
        text = f"Category: {row['category']}\nScenario: {row['scenario']}\nAnswer: {row['response']}"
        records.append(
            {
                "id": str(uuid.uuid4()),
                "text": text,
                "metadata": {
                    "category": row["category"],
                    "scenario": row["scenario"],
                    "response": row["response"],
                },
            }
        )
    return records


def embed_records(client: OpenAI, records: List[Dict]) -> List[Dict]:
    inputs = [rec["text"] for rec in records]
    resp = client.embeddings.create(input=inputs, model="text-embedding-3-small")
    vectors = []
    for rec, emb in zip(records, resp.data):
        vectors.append(
            {
                "id": rec["id"],
                "values": emb.embedding,
                "metadata": rec["metadata"],
            }
        )
    return vectors


def upsert_vectors(pinecone_client: Pinecone, index_name: str, vectors: List[Dict]) -> None:
    index = pinecone_client.Index(index_name)
    # Upsert in batches
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i : i + batch_size])


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Index FAQs into Pinecone")
    parser.add_argument("--file", required=True, help="Path to CSV or XLSX with columns: category, scenario, response")
    parser.add_argument("--index", default=os.getenv("PINECONE_INDEX", "faq-index"), help="Pinecone index name")
    args = parser.parse_args()

    load_env()
    openai_client = OpenAI(api_key=get_env("OPENAI_API_KEY"))
    pinecone_client = Pinecone(api_key=get_env("PINECONE_API_KEY"))
    environment = get_env("PINECONE_ENVIRONMENT", "us-east-1")

    ensure_index(pinecone_client, args.index, environment)
    df = read_faqs(args.file)
    records = chunk_rows(df)
    vectors = embed_records(openai_client, records)
    upsert_vectors(pinecone_client, args.index, vectors)
    print(f"Indexed {len(vectors)} records into index '{args.index}'.")


if __name__ == "__main__":
    main()


