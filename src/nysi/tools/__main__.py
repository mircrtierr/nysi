"""
Tool Calling Subsystem CLI Executable
Run via: `python -m nysi.tools [list | inspect]`
"""

import sys
from nysi.tools.builtin import register_builtin_tools
from nysi.tools.registry import ToolRegistry


def list_tools() -> None:
    """Lists registered tools and schemas."""
    print("=" * 65)
    print(" NYSI Registered Tools & Schemas")
    print("=" * 65)

    registry = ToolRegistry()
    register_builtin_tools(registry)

    for tool in registry.list_tools():
        print(f"  Tool Name   : {tool.name}")
        print(f"  Description : {tool.description}")
        print(f"  Parameters  : {list(tool.parameters.keys())}\n")
    print("=" * 65)


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "list", "inspect"):
        list_tools()


if __name__ == "__main__":
    main()
