"""Multi-agent research assistant: entry point.

    python main.py "your research topic"
    python main.py --resume <thread-id>
"""

from research_agent.cli import main

if __name__ == "__main__":
    main()
