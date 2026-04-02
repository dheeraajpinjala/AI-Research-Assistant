"""
Multi-Agent AI Research System — LangGraph Implementation

Usage:
    python main.py "your research topic here"

Example:
    python main.py "transformer architectures for protein folding"

Architecture:
    Orchestrator → Researcher → Analyst → Writer → Evaluator
                                                      ↓
                                          (conditional routing)
                                           ├→ Writer (revision)
                                           ├→ Researcher (more papers)
                                           └→ END (accepted)

Each agent is a LangGraph node. State flows through the graph.
Conditional edges from the evaluator create feedback loops for quality control.
"""

import sys
import os
import json
from datetime import datetime
from dotenv import load_dotenv

from graph import build_research_graph, create_default_state


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <research topic>")
        print('Example: python main.py "transformer architectures for protein folding"')
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    
    # Load API key
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found in .env")
        sys.exit(1)
    
    # ── Build the LangGraph pipeline ──
    print("="*70)
    print("MULTI-AGENT AI RESEARCH SYSTEM (LangGraph)")
    print("="*70)
    print(f"Query: {query}")
    print(f"Graph: orchestrator → researcher → analyst → writer → evaluator")
    print(f"Feedback loops: evaluator → writer (revision), evaluator → researcher (more papers)")
    print("="*70)
    
    graph = build_research_graph()
    
    # ── Create initial state ──
    initial_state = create_default_state(query, api_key)
    
    # ── Run the graph ──
    result = graph.invoke(initial_state)
    
    # ── Output results ──
    print("\n" + "="*70)
    print("LITERATURE REVIEW")
    print("="*70)
    print(result.get("review_content", "No review generated."))
    
    print("\n" + "="*70)
    print("EVALUATION")
    print("="*70)
    print(f"Grade: {result.get('grade', 'N/A')}")
    print(f"Writing attempts: {result.get('writing_attempts', 0)}")
    print(f"Research attempts: {result.get('research_attempts', 0)}")
    print(f"\nFeedback:\n{result.get('evaluation_feedback', 'N/A')}")
    print(f"\nImprovements:\n{result.get('improvements', 'N/A')}")
    
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)
    print(f"Themes:\n{result.get('themes', 'N/A')}")
    print(f"\nContradictions:\n{result.get('contradictions', 'N/A')}")
    print(f"\nGaps:\n{result.get('gaps', 'N/A')}")
    
    print("\n" + "="*70)
    print(f"PAPERS ({len(result.get('papers', []))} total)")
    print("="*70)
    for i, p in enumerate(result.get('papers', [])[:15], 1):
        print(f"{i}. {p.get('title')}")
        print(f"   {', '.join(p.get('authors', [])[:2])} ({p.get('year')})")
        print(f"   Citations: {p.get('citations', 0)}, Relevance: {p.get('similarity', 0):.3f}")
    
    print("\n" + "="*70)
    print("AGENT LOG")
    print("="*70)
    for msg in result.get("messages", []):
        print(f"  → {msg}")
    
    return result


if __name__ == "__main__":
    main()
