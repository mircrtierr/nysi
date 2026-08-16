"""
Multi-Agent Orchestration CLI Executable
Run via: `python -m nysi.agents [list | plan | run | inspect | benchmark | demo]`
"""

import sys
from nysi.agents.coordinator import AgentCoordinator
from nysi.agents.evaluation import evaluate_agent_system
from nysi.agents.planner import AgentPlanner
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.tokenizer.bpe import BPETokenizer


def list_agents() -> None:
    """Lists registered team agents and their capabilities."""
    coord = AgentCoordinator()
    print("=" * 65)
    print(" NYSI Multi-Agent Team Roster & Capability Boundaries")
    print("=" * 65)
    for name, agent in coord.agents.items():
        caps = agent.capabilities
        print(f"  [{name.upper()}] - {agent.description}")
        print(f"    Tools Allowed   : {agent.allowed_tools if agent.allowed_tools else 'All/None'}")
        print(f"    Max Iterations  : {agent.max_iterations}")
        print(f"    Capabilities    : Tools={caps.can_use_tools}, RAG={caps.can_use_rag}, Memory={caps.can_use_memory}")
        print()
    print("=" * 65)


def run_demo() -> None:
    """Executes multi-agent decomposition and synthesis demo."""
    vocab_size = 256
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train(["Hello agent test corpus for multi-agent synthesis."], vocab_size=vocab_size)
    model = TransformerLanguageModel(vocab_size=vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
    generator = TextGenerator(model, tokenizer)

    coord = AgentCoordinator()
    obj = "Research NYSI tokenizer architecture and calculate 1234 * 5678"

    print("=" * 65)
    print(f" Objective: '{obj}'")
    print("=" * 65)

    planned = AgentPlanner.plan_tasks(obj, coord.agents)
    print(" Execution Plan:")
    for i, t in enumerate(planned, 1):
        print(f"  Step {i}: Agent '{t.assigned_agent}' -> {t.objective}")
    print("\n Executing Multi-Agent Task Sequence...\n")

    res = coord.coordinate(obj, generator=generator)
    print(res)
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "list", "inspect"):
        list_agents()
    elif args[0] in ("run", "demo", "plan"):
        run_demo()


if __name__ == "__main__":
    main()
