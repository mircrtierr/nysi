"""
Interactive Chat Application supporting streaming output, conversational commands,
context window management, and session persistence.
"""

import argparse
import os
import sys
from typing import Any
from nysi.chat.session import ChatSession
from nysi.inference.context import ContextManager
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.model_loader import load_model_and_tokenizer


def run_chat_loop(
    session: ChatSession,
    generator: TextGenerator,
    config: GenerationConfig,
    stream: bool = True,
) -> None:
    """
    Executes interactive command-line chat loop.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 65)
    print(" NYSI Interactive Conversational Chat")
    print("=" * 65)
    print(f"  Model Parameters : {generator.model.parameter_count():,}")
    print(f"  Vocabulary Size  : {generator.model.vocab_size:,}")
    print(f"  Context Window   : {session.context_manager.max_context_length} tokens")
    print(f"  Device / Backend : CPU / NumPy")
    print("=" * 65)
    print("Type /help for interactive commands or /quit to exit.")
    print("=" * 65)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting NYSI Chat.")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit"):
                print("Goodbye!")
                break
            elif cmd == "/help":
                print("\nInteractive Commands:")
                print("  /help           : Display this help message")
                print("  /clear          : Reset conversation history")
                print("  /system <text>  : View or update system prompt")
                print("  /history        : Display conversation history")
                print("  /stats          : Display generation configuration & context stats")
                print("  /save <file>    : Export session history to JSON")
                print("  /load <file>    : Import session history from JSON")
                print("  /quit           : Exit interactive chat")
            elif cmd == "/clear":
                session.clear()
                print("Conversation history cleared.")
            elif cmd == "/system":
                if arg:
                    session.set_system_prompt(arg)
                    print(f"System prompt updated to: '{session.system_prompt}'")
                else:
                    print(f"Current System Prompt: '{session.system_prompt}'")
            elif cmd == "/history":
                print("\nConversation History:")
                for idx, m in enumerate(session.messages):
                    print(f" [{idx + 1}] {m.role.upper()}: {m.content}")
            elif cmd == "/stats":
                print("\nSession & Generation Statistics:")
                print(f"  Messages Count    : {len(session.messages)}")
                print(f"  Max Context Len   : {session.context_manager.max_context_length}")
                print(f"  Max New Tokens    : {config.max_new_tokens}")
                print(f"  Temperature       : {config.temperature}")
                print(f"  Top-K / Top-P     : {config.top_k} / {config.top_p}")
                print(f"  Repetition Penalty: {config.repetition_penalty}")
            elif cmd == "/save":
                target_file = arg if arg else "chat_history.json"
                session.export_history(target_file)
                print(f"Chat history saved to '{target_file}'.")
            elif cmd == "/load":
                target_file = arg if arg else "chat_history.json"
                if os.path.exists(target_file):
                    session.load_history(target_file)
                    print(f"Chat history loaded from '{target_file}'.")
                else:
                    print(f"Error: File '{target_file}' not found.")
            else:
                print(f"Unknown command '{cmd}'. Type /help for available commands.")
            continue

        session.add_user_message(user_input)

        print("NYSI: ", end="", flush=True)
        if stream:
            try:
                for delta in session.stream_response(generator, config=config):
                    print(delta, end="", flush=True)
                print()
            except Exception as err:
                print(f"\n[Generation Error]: {err}")
        else:
            try:
                response = session.generate_response(generator, config=config)
                print(response)
            except Exception as err:
                print(f"\n[Generation Error]: {err}")
