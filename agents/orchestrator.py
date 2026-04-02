"""
Orchestrator Node - Query Decomposition & Research Planning

This node:
1. Takes the user's research query
2. Uses LLM to decompose it into 2-3 focused search queries
3. Creates a research plan

WHY: Academic APIs return better results with short, focused queries.
"transformer architectures for protein folding" as one query returns noisy results.
Breaking it into "transformer protein folding" + "attention mechanisms molecular biology"
gives targeted results from each database.
"""

import json
import requests
import time
from typing import Dict, Any, List
from datetime import datetime
from state import ResearchState


def orchestrator_node(state: ResearchState) -> Dict[str, Any]:
    """
    LangGraph node: Plan the research workflow and decompose the query.
    
    Reads: state["query"]
    Writes: state["search_queries"], state["plan"], state["messages"]
    """
    query = state["query"]
    api_key = state.get("api_key", "")
    
    print(f"\n{'='*60}")
    print(f"ORCHESTRATOR: Planning research for '{query}'")
    print(f"{'='*60}")
    
    # ── Step 1: Decompose query into searchable sub-queries ──
    search_queries = _decompose_query(query, api_key)
    
    print(f"  Search strategies: {len(search_queries)}")
    for i, q in enumerate(search_queries, 1):
        print(f"    {i}. '{q}'")
    
    # ── Step 2: Create research plan ──
    plan = {
        "goal": query,
        "search_queries": search_queries,
        "databases": ["Semantic Scholar", "arXiv", "CrossRef", "OpenAlex", "PubMed"],
        "target_papers": 15,
        "min_year": 2018,
        "timestamp": datetime.now().isoformat()
    }
    
    return {
        "search_queries": search_queries,
        "plan": plan,
        "messages": [f"Orchestrator: Decomposed query into {len(search_queries)} search strategies"]
    }


def _decompose_query(topic: str, api_key: str) -> List[str]:
    """
    Use LLM to break a complex topic into 2-3 short, focused search queries.
    
    WHY separate queries:
    - Academic APIs have different query syntax expectations
    - Shorter queries (3-5 words) return more precise results
    - Multiple queries maximize recall across different terminology
    
    Example:
      Input: "ethical testing framework for digital humanities platforms"
      Output: ["ethics digital humanities", "testing framework platforms", 
               "digital humanities evaluation"]
    """
    queries = [topic]  # Always include the original
    
    if len(topic.split()) <= 5:
        return queries  # Short enough already
    
    if not api_key:
        return queries
    
    try:
        system_prompt = """You are a research query optimizer.

Extract 2-3 SHORT search queries (3-5 words each) that capture the KEY CONCEPTS.

Examples:
User: "transformer architectures for protein folding prediction"
Output:
transformer protein folding
attention mechanisms molecular biology
deep learning structural prediction

Return ONLY the search queries, one per line. No explanations."""

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Extract 2-3 search queries from: {topic}"}
                ],
                "temperature": 0.3,
                "max_tokens": 150
            },
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()
            extracted = result["choices"][0]["message"]["content"].strip()
            
            for line in extracted.split('\n'):
                line = line.strip().lstrip('0123456789.-) ')
                if line and len(line) > 5:
                    queries.append(line)
            
            return queries[:3]
    
    except Exception as e:
        print(f"  Query decomposition failed: {e}, using original query")
    
    return queries
