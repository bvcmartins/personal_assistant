#!/usr/bin/env python3
"""CLI entry point for the personal assistant engine.

    python agent_cli.py "what's the weather in Calgary?"   # one-shot (tools + web search)
    python agent_cli.py -i                                  # REPL
    python agent_cli.py --think "postgres or sqlite here?"  # reason-only (adaptive router)
    python agent_cli.py --health                            # probe the vLLM backend

Thin wrapper around agent_engine.main(); the agent lives in agent_engine.py.
"""
from agent_engine import main

if __name__ == "__main__":
    main()
