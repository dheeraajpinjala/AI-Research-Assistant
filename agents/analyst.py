"""
Analyst Node - Critical Analysis with Six Targeted LLM Calls

This node makes 6 separate LLM calls, each with a focused prompt:
1. Themes - major research threads
2. Contradictions - where papers disagree
3. Methodology assessment - quality of research methods
4. Trends - field evolution over time
5. Limitations - weaknesses in the body of research
6. Gaps - what's missing

WHY 6 SEPARATE CALLS instead of one mega-prompt:
- Each analysis type needs different evaluation criteria
- One prompt produces shallow results across all categories
- Six focused prompts produce deep, specific analysis per category
"""

import requests
import time
from typing import Dict, Any, List
from state import ResearchState


def analyst_node(state: ResearchState) -> Dict[str, Any]:
    papers = state.get("papers", [])
    query = state["query"]
    api_key = state.get("api_key", "")
    
    print(f"\n{'='*60}")
    print(f"ANALYST: Critical analysis of {len(papers)} papers")
    print(f"{'='*60}")
    
    if not papers:
        empty = "No papers available for analysis."
        return {
            "themes": empty, "contradictions": empty, "methodology_assessment": empty,
            "trends": empty, "limitations": empty, "gaps": empty,
            "messages": ["Analyst: No papers to analyze"]
        }
    
    summary = _build_paper_summary(papers[:20])
    
    # Single comprehensive call instead of 3 separate ones
    analysis = _call_llm(api_key, 
        """You are a senior research analyst writing a critical assessment for a peer-reviewed journal.

Analyze the provided papers and produce ALL six sections below. Be specific — cite papers by author name and year, never say "some papers" or "several studies."

1. THEMES (4-6 themes)
For each theme: a specific title (NOT vague like "AI applications"), 2-3 sentences describing what the research found, and which papers (by author, year) contribute to this theme.

2. CONTRADICTIONS
Where do papers reach opposite conclusions or use conflicting methodologies? Format: "Author1 (Year) found X, while Author2 (Year) found Y. This disagreement likely stems from [reason]." If no contradictions exist, state that explicitly and explain why the field shows consensus.

3. METHODOLOGY ASSESSMENT
Compare research methods across papers. Flag: sample sizes under 100, lack of baselines or ablation studies, no reproducibility (missing code/data), evaluation on a single dataset only, self-reported metrics without external validation. Rank the top 3 methodologically strongest papers and explain why.

4. TRENDS (by time period)
Group findings into 2018-2021, 2022-2023, and 2024-present. What methods appeared in each period? What declined? What's the current trajectory? Cite specific papers as evidence for each shift.

5. LIMITATIONS (ranked by severity)
List the top 5 limitations in this body of research, ranked from most to least severe. For each: what the limitation is, how many papers it affects, and why it matters for the field's conclusions.

6. GAPS (with suggested studies)
List 3-5 specific research gaps. For each gap: what's missing, why it matters, and a one-sentence description of a study that could address it.

Be critical, not generous. A weak paper is weak even if it's recent.""", 
        f"Topic: {query}\n\n{summary}", "Full analysis")
    
    return {
        "themes": analysis,
        "contradictions": analysis,
        "methodology_assessment": analysis,
        "trends": analysis,
        "limitations": analysis,
        "gaps": analysis,
        "messages": ["Analyst: Completed comprehensive critical analysis (1 call)"]
    }

def _build_paper_summary(papers: List[Dict]) -> str:
    """Build paper summary with quality indicators for analysis prompts."""
    summary = f"Total papers: {len(papers)}\n"
    
    for i, p in enumerate(papers, 1):
        citations = p.get('citations', 0)
        if citations >= 20:
            tag = "[HIGH IMPACT]"
        elif citations >= 10:
            tag = "[ESTABLISHED]"
        elif citations >= 5:
            tag = "[MODERATE]"
        elif p.get('year') and p['year'] >= 2024:
            tag = "[RECENT/PRELIMINARY]"
        else:
            tag = "[LIMITED EVIDENCE]"
        
        summary += f"\nPaper {i} {tag}:"
        summary += f"\n  Title: {p.get('title')}"
        summary += f"\n  Authors: {', '.join(p.get('authors', [])[:3])}"
        summary += f"\n  Year: {p.get('year')}, Citations: {citations}"
        if p.get('abstract'):
            summary += f"\n  Abstract: {p['abstract'][:400]}..."
        else:
            summary += "\n  [NO ABSTRACT]"
    
    return summary


# ═══════════════════════════════════════════════════════════
# ANALYSIS PROMPTS (each tuned for its specific task)
# ═══════════════════════════════════════════════════════════

_THEMES_PROMPT = """You are identifying SPECIFIC research themes. Create 4-6 themes.

GOOD: "Automated assessment of credit transfer using Word2Vec embeddings"
BAD: "Using technology" (too vague)

Be specific, substantive. Include 2-3 sentence descriptions per theme."""

_CONTRADICTIONS_PROMPT = """You are identifying CONTRADICTIONS between papers.

Look for: opposite conclusions, conflicting evidence, methodology disagreements,
different interpretations of same phenomena.

Be specific: "Paper X found Y, while Paper Z found the opposite."
If no contradictions exist, say so explicitly."""

_METHODOLOGY_PROMPT = """You are evaluating METHODOLOGICAL QUALITY.

Assess: study design quality, sample sizes, data collection, analysis rigor,
limitations and biases. Flag: small samples, lack of controls, weak evidence.
Compare strengths/weaknesses across papers. Be critical but fair."""

_TRENDS_PROMPT = """You are identifying RESEARCH TRENDS.

Look for: methodological evolution, emerging techniques, growing focus areas,
declining approaches, gaps becoming priorities. Note temporal patterns with years."""

_LIMITATIONS_PROMPT = """You are identifying LIMITATIONS in the research.

Look for: small/unrepresentative samples, lack of longitudinal data, self-report biases,
generalizability issues, lack of replication, theoretical gaps.
Be explicit: "Papers lack X" or "No papers examine Y"."""

_GAPS_PROMPT = """You are identifying RESEARCH GAPS.

Look for: unanswered questions, understudied populations, missing methodological
approaches, lack of replication, theoretical gaps, unexplored practical applications.
Be specific about what's MISSING from the literature."""


def _call_llm(api_key: str, system_prompt: str, user_prompt: str, task_name: str) -> str:
    """Make a focused LLM call with retry logic."""
    if not api_key:
        return f"{task_name} unavailable (no API key)"
    
    for attempt in range(3):
        try:
            if attempt > 0:
                time.sleep(20 * (attempt + 1))
            else:
                time.sleep(15)
            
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
                    "max_tokens": 2000
                },
                timeout=30
            )
            
            if resp.status_code == 200:
                print(f"  {task_name}: done")
                return resp.json()["choices"][0]["message"]["content"]
            elif resp.status_code == 429:
                print(f"  {task_name}: rate limited, retrying...")
                continue
            else:
                return f"{task_name} failed: HTTP {resp.status_code}"
        except Exception as e:
            if attempt < 2:
                continue
            return f"{task_name} failed: {e}"
    
    return f"{task_name} failed after 3 attempts"
