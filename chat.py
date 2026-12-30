"""Terminal chat with the agent. Shows which tools it called.

Run:  python chat.py
"""
import config
from agent import EnergyAgent


def main():
    agent = EnergyAgent()
    history = []
    print(f"Energy assistant ({config.CHAT_MODEL}). Type 'exit' to quit, 'reset' to clear history.\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if q.lower() == "reset":
            history = []
            print("(history cleared)\n")
            continue
        if not q:
            continue
        r = agent.ask(q, history)
        history = agent.last_contents
        for tc in r.tool_calls:
            print(f"  -> tool: {tc['name']}({tc['args']})")
        cost = f", ~${r.cost_usd:.5f}" if r.cost_usd is not None else ""
        print(f"\nAgent: {r.answer}\n  [{r.steps} steps, {r.latency_s}s, "
              f"{r.input_tokens} in / {r.output_tokens} out tokens{cost}]\n")


if __name__ == "__main__":
    main()
