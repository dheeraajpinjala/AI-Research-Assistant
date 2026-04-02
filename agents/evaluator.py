"""
Evaluator Node - Quality Assessment with Revision Routing

This node:
1. Uses LLM to evaluate the review quality
2. Assigns a letter grade
3. Generates specific improvement feedback
4. Sets routing signals: should we revise the writing? need more research?

This is the QUALITY GATE that enables LangGraph's conditional edges.
If grade < B, it routes back to the writer with specific feedback.
If the evaluator detects insufficient paper coverage, it can route back to the researcher.
"""

import requests
import time
from typing import Dict, Any, List
from datetime import datetime
from state import ResearchState


def evaluator_node(state: ResearchState) -> Dict[str, Any]:
    """
    LangGraph node: Evaluate quality and set routing signals.
    
    Reads: state["papers"], state["review_content"], state["query"],
           state["review_word_count"]
    Writes: state["grade"], state["evaluation_feedback"], state["improvements"],
            state["evaluation_metrics"], state["revision_feedback"],
            state["needs_more_research"], state["messages"]
    """
    papers = state.get("papers", [])
    review = state.get("review_content", "")
    query = state["query"]
    word_count = state.get("review_word_count", 0)
    api_key = state.get("api_key", "")
    writing_attempts = state.get("writing_attempts", 0)
    
    print(f"\n{'='*60}")
    print(f"EVALUATOR: Assessing quality")
    print(f"{'='*60}")
    
    if not papers or not review:
        return {
            "grade": "F",
            "evaluation_feedback": "Insufficient data for evaluation.",
            "improvements": "",
            "revision_feedback": "",
            "needs_more_research": False,
            "messages": ["Evaluator: Nothing to evaluate"]
        }
    
    # ── LLM evaluation ──
    papers_summary = _summarize_papers(papers[:15])
    review_preview = review[:2000]
    
    eval_result = _evaluate_quality(api_key, papers_summary, review_preview, query, len(papers), word_count)
    improvements = _suggest_improvements(api_key, papers_summary, review_preview, eval_result)
    
    # ── Assign grade ──
    grade = _extract_grade(eval_result)
    
    # ── Calculate metrics ──
    metrics = {
        'paper_count': len(papers),
        'avg_citations': sum(p.get('citations', 0) for p in papers) / len(papers) if papers else 0,
        'top_relevance': papers[0].get('similarity', 0) if papers else 0,
        'review_word_count': word_count,
        'databases_used': len(set(p.get('source') for p in papers if p.get('source')))
    }
    
    # ── Set routing signals for LangGraph conditional edges ──
    needs_revision = grade in ("C", "F") and writing_attempts < state.get("max_writing_attempts", 2)
    needs_research = len(papers) < 5 and state.get("research_attempts", 0) < state.get("max_research_attempts", 2)
    
    revision_feedback = ""
    if needs_revision:
        revision_feedback = f"Grade: {grade}. Issues to fix:\n{improvements}"
    
    print(f"  Grade: {grade}")
    print(f"  Needs revision: {needs_revision}")
    print(f"  Needs more research: {needs_research}")
    
    return {
        "grade": grade,
        "evaluation_feedback": eval_result,
        "improvements": improvements,
        "evaluation_metrics": metrics,
        "revision_feedback": revision_feedback,
        "needs_more_research": needs_research,
        "messages": [f"Evaluator: Grade {grade} — {'routing to revision' if needs_revision else 'accepted'}"]
    }


def _summarize_papers(papers: List[Dict]) -> str:
    summary = f"Total papers: {len(papers)}\n"
    for i, p in enumerate(papers[:10], 1):
        year = p.get('year') or 'N/A'
        summary += f"{i}. {p.get('title')} ({', '.join(p.get('authors', [])[:2])}, {year})\n"
        summary += f"   Citations: {p.get('citations', 0)}, Relevance: {p.get('similarity', 0):.2f}\n"
    return summary


def _evaluate_quality(api_key, papers_info, review_preview, topic, paper_count, word_count):
    system = """You are a senior academic peer reviewer. Assess:
1. Paper selection quality
2. Review structure and coherence
3. Citation appropriateness
4. Comprehensive coverage
5. Academic rigor

Provide a 2-3 paragraph evaluation with specific strengths and weaknesses."""

    user = f"""Topic: {topic}
Papers: {paper_count}, Review: {word_count} words

Papers:\n{papers_info}

Review:\n{review_preview}

Evaluate critically."""

    return _call_llm(api_key, system, user, "Quality evaluation")


def _suggest_improvements(api_key, papers_info, review_preview, current_eval):
    system = """You are a research advisor. Based on the evaluation, provide 3-5 SPECIFIC, ACTIONABLE improvements.

GOOD: "Add comparison of methodology X vs Y" or "Include the highly-cited paper by Smith (2023)"
BAD: "Improve quality" (too vague)"""

    user = f"""Evaluation:\n{current_eval}\n\nPapers:\n{papers_info}\n\nReview:\n{review_preview}\n\nProvide 3-5 specific improvements."""

    return _call_llm(api_key, system, user, "Improvements")


def _extract_grade(evaluation: str) -> str:
    lower = evaluation.lower()
    if 'excellent' in lower or 'outstanding' in lower:
        return 'A+'
    elif 'strong' in lower or 'very good' in lower:
        return 'A'
    elif 'good' in lower or 'adequate' in lower or 'solid' in lower:
        return 'B'
    elif 'weak' in lower or 'insufficient' in lower or 'poor' in lower:
        return 'C'
    elif 'fail' in lower:
        return 'F'
    return 'B'


def _call_llm(api_key, system_prompt, user_prompt, task_name):
    if not api_key:
        return f"{task_name} unavailable"
    
    for attempt in range(3):
        try:
            time.sleep(10 if attempt == 0 else 5 * (attempt + 1))
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "temperature": 0.6,
                    "max_tokens": 1000
                },
                timeout=30
            )
            if resp.status_code == 200:
                print(f"  {task_name}: done")
                return resp.json()["choices"][0]["message"]["content"]
            elif resp.status_code == 429:
                continue
        except Exception as e:
            if attempt < 2:
                continue
            return f"{task_name} failed: {e}"
    
    return f"{task_name} failed after 3 attempts"
