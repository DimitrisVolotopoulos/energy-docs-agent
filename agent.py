"""The agent loop: the LLM decides -> we run the tool -> we return the result -> repeat."""
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import types

import config
from tools import FUNCTION_DECLARATIONS, Retriever, make_tool_runner

SYSTEM_PROMPT = """You are an energy assistant for small businesses.

Rules:
1. For any factual question, first call `search_documents`. Answer ONLY from what the
   documents say. Do not use outside knowledge for facts, prices or programme details.
2. If the documents do not contain the answer, say clearly that you could not find it
   in the available documents. Never invent numbers.
3. For any consumption or cost calculation, call `calculate_energy_cost`. Never do the
   arithmetic yourself. If a needed value (e.g. the price) is in the documents, search for it first.
4. Cite your sources at the end as [source, page] (omit the page if it is null).
5. Reply in the same language as the user. Be concise and practical.
"""


@dataclass
class AgentResult:
    answer: str
    tool_calls: list = field(default_factory=list)   # [{name, args, result}]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    steps: int = 0

    @property
    def cost_usd(self):
        return config.estimate_cost(self.input_tokens, self.output_tokens)


class EnergyAgent:
    def __init__(self, client=None):
        self.client = client or genai.Client()
        self.run_tool = make_tool_runner(Retriever(self.client))
        self.gen_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=FUNCTION_DECLARATIONS)],
            temperature=0.2,
        )

    def ask(self, question: str, history: list | None = None) -> AgentResult:
        """Answer one question. `history` is an optional list of previous types.Content."""
        start = time.time()
        contents = list(history or []) + [
            types.Content(role="user", parts=[types.Part(text=question)])
        ]
        result = AgentResult(answer="")

        for step in range(1, config.MAX_AGENT_STEPS + 1):
            result.steps = step
            response = config.with_retry(
                self.client.models.generate_content,
                model=config.CHAT_MODEL, contents=contents, config=self.gen_config,
            )
            usage = response.usage_metadata
            if usage:
                result.input_tokens += usage.prompt_token_count or 0
                result.output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

            calls = response.function_calls or []
            if not calls:                                  # model produced a final answer
                result.answer = response.text or "(empty response)"
                contents.append(response.candidates[0].content)
                break

            # Keep the model's turn (incl. thought signatures) in the conversation
            contents.append(response.candidates[0].content)
            tool_parts = []
            for call in calls:
                args = dict(call.args or {})
                output = self.run_tool(call.name, args)
                result.tool_calls.append({"name": call.name, "args": args, "result": output})
                tool_parts.append(types.Part.from_function_response(
                    name=call.name, response=output))
            contents.append(types.Content(role="user", parts=tool_parts))
        else:
            result.answer = "Sorry, I could not complete this request within the step limit."

        result.latency_s = round(time.time() - start, 2)
        self.last_contents = contents   # lets the chat keep multi-turn history
        return result
