"""
Writer Node - Critical Literature Review Generation

KEY DESIGN DECISIONS:
1. SYNTHESIZE, don't summarize: Group findings by themes, not by paper
2. Citation diversity: Each paper cited max 3 times to prevent over-citing
3. Evidence strength: High-citation papers get stronger claims, preliminary work flagged
4. Word count target: 2000-2500 words (tested sweet spot — shorter loses depth, longer adds filler)
5. On REVISION: receives feedback from evaluator and improves specific weaknesses
"""

import requests
import time
from typing import Dict, Any, List
from datetime import datetime
from state import ResearchState


def writer_node(state: ResearchState) -> Dict[str, Any]:
    """
    LangGraph node: Write a synthesized literature review.
    
    Reads: state["query"], state["papers"], state["themes"], state["contradictions"],
           state["gaps"], state["research_summary"], state["revision_feedback"],
           state["writing_attempts"]
    Writes: state["review_content"], state["review_word_count"], 
            state["citation_stats"], state["writing_attempts"], state["messages"]
    """
    query = state["query"]
    papers = state.get("papers", [])
    api_key = state.get("api_key", "")
    attempt = state.get("writing_attempts", 0) + 1
    revision_feedback = state.get("revision_feedback", "")
    
    is_revision = attempt > 1
    
    print(f"\n{'='*60}")
    print(f"WRITER {'(REVISION ' + str(attempt) + ')' if is_revision else ''}: Creating literature review")
    print(f"{'='*60}")
    
    if not papers:
        return {
            "review_content": "Insufficient papers for literature review.",
            "review_word_count": 0,
            "writing_attempts": attempt,
            "messages": ["Writer: No papers available for review"]
        }
    
    # Build context from analyst output
    context = f"Research findings:\n{state.get('research_summary', '')}\n\n"
    context += f"Themes:\n{state.get('themes', '')}\n\n"
    context += f"Contradictions:\n{state.get('contradictions', '')}\n\n"
    context += f"Gaps:\n{state.get('gaps', '')}"
    
    # Format papers with quality tags
    paper_info = _format_papers(papers[:20])
    
    # Build prompt (different for first write vs revision)
    if is_revision and revision_feedback:
        user_prompt = f"""Topic: {query}

REVISION REQUIRED. Previous draft had these issues:
{revision_feedback}

Fix the issues above while maintaining the strengths.

Analysis context:
{context}

{paper_info}

Write an IMPROVED 2000-2500 word literature review addressing the feedback."""
    else:
        user_prompt = f"""Topic: {query}

Analysis context:
{context}

{paper_info}

Write a CRITICAL, SYNTHESIZED 2000-2500 word literature review."""
    
    try:
        time.sleep(60)
        
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {"role": "system", "content": _WRITER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.6,
                "max_tokens": 6000
            },
            timeout=60
        )
        
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            word_count = len(content.split())
            citation_stats = _analyze_citations(content, papers)
            
            print(f"  Words: {word_count}")
            print(f"  Papers cited: {citation_stats['unique_papers_cited']}/{len(papers)}")
            
            return {
                "review_content": content,
                "review_word_count": word_count,
                "citation_stats": citation_stats,
                "writing_attempts": attempt,
                "messages": [f"Writer: {'Revised' if is_revision else 'Created'} {word_count}-word review (attempt {attempt})"]
            }
        else:
            raise Exception(f"API error: {resp.status_code}")
    
    except Exception as e:
        print(f"  Writing failed: {e}")
        return {
            "review_content": f"Literature review generation failed: {e}",
            "review_word_count": 0,
            "writing_attempts": attempt,
            "messages": [f"Writer: Failed on attempt {attempt}: {e}"]
        }


def _format_papers(papers: List[Dict]) -> str:
    """Format papers with quality indicators and citation rules."""
    info = "\nPAPERS TO CITE:\n"
    
    for i, p in enumerate(papers, 1):
        citations = p.get('citations', 0)
        year = p.get('year')
        
        if citations >= 20:
            tag = "HIGH IMPACT"
        elif citations >= 10:
            tag = "MODERATE IMPACT"
        elif year and year >= 2024:
            tag = "RECENT (cite as preliminary)"
        else:
            tag = "LIMITED IMPACT"
        
        authors = p.get('authors', [])
        if len(authors) >= 3:
            author_str = f"{authors[0]} et al."
        elif len(authors) == 2:
            author_str = f"{authors[0]} and {authors[1]}"
        elif authors:
            author_str = authors[0]
        else:
            author_str = "Unknown"
        
        info += f"\n{i}. [{tag}] {p.get('title')}"
        info += f"\n   {author_str} ({year}), Citations: {citations}"
        if p.get('abstract'):
            info += f"\n   Abstract: {p['abstract'][:400]}..."
        else:
            info += "\n   [NO ABSTRACT]"
    
    return info


def _analyze_citations(content: str, papers: List[Dict]) -> Dict[str, Any]:
    """Check citation diversity in the generated review."""
    counts = {}
    for p in papers:
        authors = p.get('authors', [])
        if not authors or not p.get('year'):
            continue
        last_name = authors[0].split()[-1] if authors else ""
        counts[p.get('title', '')[:50]] = content.count(last_name)
    
    return {
        'unique_papers_cited': len([c for c in counts.values() if c > 0]),
        'max_citations_per_paper': max(counts.values()) if counts else 0,
    }


_WRITER_SYSTEM_PROMPT = """You are an expert academic writer creating HIGH-QUALITY literature reviews.

RULES:
1. SYNTHESIZE, DON'T SUMMARIZE
   BAD: "Paper A found X. Paper B found Y."
   GOOD: "Research converges on X (Smith et al., 2020; Jones, 2021), though Brown (2022) challenges..."

2. CITATION DIVERSITY: Each paper cited MAXIMUM 3 times total.

3. CRITICAL ANALYSIS REQUIRED: Compare methodologies, identify contradictions, evaluate evidence strength.

4. STRUCTURE: Introduction → Methodology Overview → Key Findings (by theme) → Critical Analysis → Research Gaps → Future Directions → Conclusion

5. EVIDENCE STRENGTH: Stronger claims for highly-cited papers. Flag preliminary/recent work explicitly.

6. ACADEMIC TONE: "suggests," "demonstrates," "in contrast," "however"

Citation format: (Author et al., Year). Use actual author names from data provided.
Write 2000-2500 words."""
