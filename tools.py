"""The tools the agent can call. Each tool = a Python function + a declaration
(name, description, JSON schema) that tells the LLM when and how to use it."""
import json
import os

import numpy as np
from google.genai import types

import config


class Retriever:
    """Step 2 of RAG: find the chunks most similar to a question."""

    def __init__(self, client, index_dir: str = config.INDEX_DIR):
        self.client = client
        self.vectors = np.load(os.path.join(index_dir, "vectors.npy"))
        with open(os.path.join(index_dir, "chunks.json"), encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(self, query: str, top_k: int = config.TOP_K) -> list[dict]:
        result = config.with_retry(
            self.client.models.embed_content,
            model=config.EMBED_MODEL,
            contents=[query],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        q = np.array(result.embeddings[0].values, dtype=np.float32)
        q /= np.linalg.norm(q)
        scores = self.vectors @ q                      # cosine similarity
        best = np.argsort(-scores)[:top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in best]


def calculate_energy_cost(power_watts: float, hours_per_day: float, days: int,
                          price_per_kwh: float) -> dict:
    """Deterministic calculation - we don't let the LLM do arithmetic in its head."""
    kwh = power_watts / 1000 * hours_per_day * days
    return {
        "energy_kwh": round(kwh, 2),
        "cost_eur": round(kwh * price_per_kwh, 2),
        "formula": f"{power_watts}W / 1000 x {hours_per_day}h x {days} days = {kwh:.2f} kWh; "
                   f"{kwh:.2f} kWh x {price_per_kwh} EUR/kWh",
    }


FUNCTION_DECLARATIONS = [
    {
        "name": "search_documents",
        "description": "Search the company's energy documents. Use it for ANY question about "
                       "energy saving, tariffs, prices, programmes or recommendations. "
                       "Returns the most relevant passages with their source.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "A focused search query, ideally in the document's language."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculate_energy_cost",
        "description": "Calculate energy consumption (kWh) and cost (EUR) of a device. "
                       "Always use this instead of doing arithmetic yourself.",
        "parameters": {
            "type": "object",
            "properties": {
                "power_watts": {"type": "number", "description": "Device power in watts (W)."},
                "hours_per_day": {"type": "number", "description": "Hours of use per day."},
                "days": {"type": "integer", "description": "Number of days."},
                "price_per_kwh": {"type": "number", "description": "Electricity price in EUR per kWh."},
            },
            "required": ["power_watts", "hours_per_day", "days", "price_per_kwh"],
        },
    },
]


def make_tool_runner(retriever: Retriever):
    """Return a function that executes a tool call coming from the model."""

    def run(name: str, args: dict) -> dict:
        try:
            if name == "search_documents":
                hits = retriever.search(args["query"])
                return {"results": [
                    {"source": h["source"], "page": h["page"], "score": h["score"], "text": h["text"]}
                    for h in hits
                ]}
            if name == "calculate_energy_cost":
                return calculate_energy_cost(**args)
            return {"error": f"Unknown tool: {name}"}
        except Exception as e:  # return errors to the model instead of crashing
            return {"error": f"{type(e).__name__}: {e}"}

    return run
