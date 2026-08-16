"""
Memory Subsystem CLI Executable
Run via: `python -m nysi.memory [list | inspect]`
"""

import sys
from nysi.memory.memory import MemoryManager


def list_memories() -> None:
    """Lists long-term memory store entries."""
    print("=" * 65)
    print(" NYSI Long-Term Memory Inspection")
    print("=" * 65)

    mgr = MemoryManager()
    mgr.remember("User prefers Python programming language.", importance=1.5)
    mgr.remember("NYSI architecture uses Pre-LayerNorm Transformer blocks.", importance=1.0)

    memories = mgr.store.list_all()
    print(f"Total Stored Memories: {len(memories)}\n")

    for idx, mem in enumerate(memories, 1):
        print(f"  [{idx}] ID: {mem.memory_id} (Importance: {mem.importance:.1f})")
        print(f"      Content: '{mem.content}'\n")

    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "list", "inspect"):
        list_memories()


if __name__ == "__main__":
    main()
