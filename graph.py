"""
LangGraph Research Pipeline - StateGraph Definition

This is the CORE of the system. It defines:
1. The graph nodes (one per agent)
2. The edges (flow between agents)
3. The CONDITIONAL edges (feedback loops based on quality)

GRAPH STRUCTURE:
    
    orchestrator
        │
        ▼
    researcher ◄──────────────┐
        │                     │
        ▼                     │
    analyst                   │
        │                     │
        ▼                     │
    writer ◄──────┐           │
        │         │           │
        ▼         │           │
    evaluator ────┤           │
        │         │           │
        ├─────────┘           │
        │  (grade < B →       │
        │   revise writing)   │
        │                     │
        ├─────────────────────┘
        │  (< 5 papers → 
        │   search again)
        │
        ▼
       END

KEY LANGGRAPH CONCEPTS:
- StateGraph: Manages typed state that flows through all nodes
- add_node: Registers a function as a graph node
- add_edge: Creates a fixed connection between nodes
- add_conditional_edges: Routes based on state (THIS is the feedback loop)
- START/END: Built-in entry/exit points
"""

from langgraph.graph import StateGraph, START, END
from state import ResearchState
from agents.orchestrator import orchestrator_node
from agents.researcher import researcher_node
from agents.analyst import analyst_node
from agents.writer import writer_node
from agents.evaluator import evaluator_node


def should_continue_after_evaluation(state: ResearchState) -> str:
    """
    CONDITIONAL ROUTING after the evaluator runs.
    
    This is the quality gate that makes LangGraph valuable.
    Based on the evaluator's grade and attempt counts, we decide:
    
    1. "end" → Grade is acceptable (B or above), or we've exhausted retries
    2. "revise_writing" → Grade is C/F and we haven't hit max writing attempts
    3. "more_research" → Too few papers and we haven't hit max research attempts
    
    Without LangGraph, this would require messy while loops and manual state tracking.
    With LangGraph, it's a clean routing function.
    """
    grade = state.get("grade", "B")
    writing_attempts = state.get("writing_attempts", 0)
    max_writing = state.get("max_writing_attempts", 2)
    research_attempts = state.get("research_attempts", 0)
    max_research = state.get("max_research_attempts", 2)
    needs_more_research = state.get("needs_more_research", False)
    papers = state.get("papers", [])
    
    # Priority 1: If we need more papers and haven't exhausted research retries
    if needs_more_research and research_attempts < max_research:
        print(f"\n→ ROUTING: Back to researcher (only {len(papers)} papers, attempt {research_attempts}/{max_research})")
        return "more_research"
    
    # Priority 2: If grade is low and we haven't exhausted writing retries
    if grade in ("C", "F") and writing_attempts < max_writing:
        print(f"\n→ ROUTING: Back to writer for revision (grade: {grade}, attempt {writing_attempts}/{max_writing})")
        return "revise_writing"
    
    # Priority 3: Accept the result
    print(f"\n→ ROUTING: Complete (grade: {grade})")
    return "end"


def build_research_graph() -> StateGraph:
    """
    Build the LangGraph research pipeline.
    
    Returns a compiled graph that can be invoked with:
        result = graph.invoke({"query": "your topic", "api_key": "xxx"})
    """
    
    # ── Create the graph with our typed state ──
    graph = StateGraph(ResearchState)
    
    # ── Register all nodes ──
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("writer", writer_node)
    graph.add_node("evaluator", evaluator_node)
    
    # ── Define the flow ──
    
    # Entry point → Orchestrator
    graph.add_edge(START, "orchestrator")
    
    # Orchestrator → Researcher (always)
    graph.add_edge("orchestrator", "researcher")
    
    # Researcher → Analyst (always)
    graph.add_edge("researcher", "analyst")
    
    # Analyst → Writer (always)
    graph.add_edge("analyst", "writer")
    
    # Writer → Evaluator (always)
    graph.add_edge("writer", "evaluator")
    
    # Evaluator → CONDITIONAL ROUTING (this is the feedback loop)
    graph.add_conditional_edges(
        "evaluator",
        should_continue_after_evaluation,
        {
            "end": END,                    # Accept result
            "revise_writing": "writer",    # Loop back to writer with feedback
            "more_research": "researcher", # Loop back to researcher for more papers
        }
    )
    
    # ── Compile and return ──
    return graph.compile()


def create_default_state(query: str, api_key: str) -> dict:
    """
    Create the initial state with defaults for all fields.
    
    LangGraph requires all state keys to have initial values.
    """
    return {
        # Input
        "query": query,
        "api_key": api_key,
        
        # Orchestrator
        "search_queries": [],
        "plan": {},
        
        # Researcher
        "raw_papers": [],
        "papers": [],
        "total_found": 0,
        "databases_searched": [],
        "research_summary": "",
        
        # Analyst
        "themes": "",
        "contradictions": "",
        "methodology_assessment": "",
        "trends": "",
        "limitations": "",
        "gaps": "",
        
        # Writer
        "review_content": "",
        "review_word_count": 0,
        "citation_stats": {},
        
        # Evaluator
        "grade": "",
        "evaluation_feedback": "",
        "improvements": "",
        "evaluation_metrics": {},
        
        # Control flow
        "writing_attempts": 0,
        "research_attempts": 0,
        "max_writing_attempts": 2,   # Max 2 writing revisions
        "max_research_attempts": 2,  # Max 2 research rounds
        "revision_feedback": "",
        "needs_more_research": False,
        
        # Metadata
        "messages": [],
        "error": None,
    }
