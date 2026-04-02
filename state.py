"""
LangGraph State Definition

This TypedDict defines the shared state that flows through all nodes in the graph.
Every node reads from and writes to this state.
"""

from typing import TypedDict, List, Dict, Any, Optional, Annotated
import operator


class ResearchState(TypedDict):
    """
    Shared state for the multi-agent research pipeline.
    
    LangGraph passes this state to every node. Each node reads what it needs
    and returns updates to specific keys.
    """
    
    # ── Input ──
    query: str                              # User's research topic
    api_key: str                            # API key for Groq
    
    # ── Orchestrator output ──
    search_queries: List[str]               # Decomposed queries for database search
    plan: Dict[str, Any]                    # Research plan from orchestrator
    
    # ── Researcher output ──
    raw_papers: List[Dict[str, Any]]        # All papers before dedup/filtering
    papers: List[Dict[str, Any]]            # Filtered, ranked papers
    total_found: int                        # Total papers found across all databases
    databases_searched: List[str]           # Which databases were queried
    research_summary: str                   # LLM analysis of papers
    
    # ── Analyst output ──
    themes: str                             # Identified research themes
    contradictions: str                     # Contradictions between papers
    methodology_assessment: str             # Methodological quality evaluation
    trends: str                             # Research trends over time
    limitations: str                        # Limitations in the body of research
    gaps: str                               # Research gaps
    
    # ── Writer output ──
    review_content: str                     # The literature review text
    review_word_count: int                  # Word count
    citation_stats: Dict[str, Any]          # Citation diversity metrics
    
    # ── Evaluator output ──
    grade: str                              # Letter grade (A+, A, B, C, F)
    evaluation_feedback: str                # Detailed evaluation
    improvements: str                       # Specific improvement suggestions
    evaluation_metrics: Dict[str, Any]      # Numeric quality metrics
    
    # ── Control flow ──
    writing_attempts: int                   # How many times the writer has run
    research_attempts: int                  # How many times the researcher has run
    max_writing_attempts: int               # Max revisions before stopping
    max_research_attempts: int              # Max re-searches before stopping
    revision_feedback: str                  # Feedback passed to writer on revision
    needs_more_research: bool               # Flag: evaluator wants more papers
    
    # ── Metadata ──
    messages: Annotated[List[str], operator.add]  # Append-only log of agent actions
    error: Optional[str]                    # Error message if something fails
