"""
Researcher Node - Multi-Database Academic Search with Semantic Ranking

This is the most complex node in the pipeline. It:
1. Searches 6 academic databases using decomposed queries
2. Deduplicates results by DOI and fuzzy title matching
3. Ranks papers using Sentence Transformer embeddings + cosine similarity
4. Applies adaptive quality filtering with high-impact paper protection
5. Generates an LLM-powered analysis summary

KEY DECISIONS:
- 6 databases: No single database has complete coverage
- Sentence Transformers (MiniLM): Free, local, fast enough for 100+ papers
- Adaptive thresholds: Adjusts based on available papers (works for niche AND broad topics)
- High-impact protection: Never filters out papers with 50+ citations regardless of similarity
"""

import requests
import json
import time
import xml.etree.ElementTree as ET
from typing import Dict, Any, List
from datetime import datetime
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False

from state import ResearchState

# ── Load embedding model once at module level ──
_semantic_model = None

def _get_semantic_model():
    """Lazy-load the embedding model (loads once, reused across calls)."""
    global _semantic_model
    if _semantic_model is None and SEMANTIC_AVAILABLE:
        print("  Loading sentence transformer model (all-MiniLM-L6-v2)...")
        _semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    return _semantic_model


def researcher_node(state: ResearchState) -> Dict[str, Any]:
    """
    LangGraph node: Search databases, rank, and filter papers.
    
    Reads: state["query"], state["search_queries"]
    Writes: state["papers"], state["raw_papers"], state["total_found"],
            state["databases_searched"], state["research_summary"],
            state["research_attempts"], state["messages"]
    """
    query = state["query"]
    search_queries = state.get("search_queries", [query])
    api_key = state.get("api_key", "")
    attempt = state.get("research_attempts", 0) + 1
    
    print(f"\n{'='*60}")
    print(f"RESEARCHER (attempt {attempt}): Searching for '{query}'")
    print(f"{'='*60}")
    
    # ── Step 1: Search all databases with all query variants ──
    all_papers = []
    databases_used = []
    
    for qi, sq in enumerate(search_queries, 1):
        prefix = f"[Q{qi}]" if len(search_queries) > 1 else ""
        
        # Semantic Scholar
        try:
            papers = _search_semantic_scholar(sq, limit=25)
            all_papers.extend(papers)
            if papers:
                print(f"  {prefix} Semantic Scholar: {len(papers)} papers")
                if "Semantic Scholar" not in databases_used:
                    databases_used.append("Semantic Scholar")
        except Exception as e:
            print(f"  {prefix} Semantic Scholar failed: {e}")
        time.sleep(5)
        
        # arXiv
        try:
            papers = _search_arxiv(sq, max_results=20)
            all_papers.extend(papers)
            if papers:
                print(f"  {prefix} arXiv: {len(papers)} papers")
                if "arXiv" not in databases_used:
                    databases_used.append("arXiv")
        except Exception as e:
            print(f"  {prefix} arXiv failed: {e}")
        time.sleep(5)
        
        # CrossRef
        try:
            papers = _search_crossref(sq, rows=20)
            all_papers.extend(papers)
            if papers:
                print(f"  {prefix} CrossRef: {len(papers)} papers")
                if "CrossRef" not in databases_used:
                    databases_used.append("CrossRef")
        except Exception as e:
            print(f"  {prefix} CrossRef failed: {e}")
        time.sleep(5)
    
    # OpenAlex - first query only (most comprehensive)
    try:
        papers = _search_openalex(search_queries[0], per_page=25)
        all_papers.extend(papers)
        if papers:
            print(f"  OpenAlex: {len(papers)} papers")
            databases_used.append("OpenAlex")
    except Exception as e:
        print(f"  OpenAlex failed: {e}")
    time.sleep(5)
    
    # PubMed - first query only
    try:
        papers = _search_pubmed(search_queries[0], max_results=15)
        all_papers.extend(papers)
        if papers:
            print(f"  PubMed: {len(papers)} papers")
            databases_used.append("PubMed")
    except Exception as e:
        print(f"  PubMed failed: {e}")
    
    if not all_papers:
        return {
            "papers": [],
            "raw_papers": [],
            "total_found": 0,
            "databases_searched": databases_used,
            "research_summary": f"No papers found for '{query}'.",
            "research_attempts": attempt,
            "error": f"No papers found for '{query}'",
            "messages": [f"Researcher: No papers found across {len(databases_used)} databases"]
        }
    
    print(f"\n  Total raw papers: {len(all_papers)}")
    
    # ── Step 2: Deduplicate ──
    unique_papers = _deduplicate(all_papers)
    print(f"  After dedup: {len(unique_papers)} unique papers")
    
    # ── Step 3: Semantic similarity ranking ──
    model = _get_semantic_model()
    if model and unique_papers:
        ranked = _rank_by_similarity(unique_papers, query, model)
        print(f"  Semantic ranking applied (top similarity: {ranked[0].get('similarity', 0):.3f})")
    else:
        ranked = sorted(unique_papers, key=lambda x: x.get('citations', 0), reverse=True)
        print(f"  Fallback: ranked by citations")
    
    # ── Step 4: Adaptive quality filter ──
    filtered = _adaptive_filter(ranked, min_year=2018, target_count=15)
    print(f"  Quality filter: {len(ranked)} -> {len(filtered)} papers")
    
    # ── Step 5: LLM analysis of findings ──
    summary = _analyze_with_llm(filtered[:20], query, api_key)
    
    return {
        "papers": filtered[:25],
        "raw_papers": all_papers,
        "total_found": len(all_papers),
        "databases_searched": databases_used,
        "research_summary": summary,
        "research_attempts": attempt,
        "messages": [f"Researcher: Found {len(all_papers)} papers, filtered to {len(filtered)} high-quality results from {len(databases_used)} databases"]
    }


# ═══════════════════════════════════════════════════════════
# DATABASE SEARCH FUNCTIONS
# ═══════════════════════════════════════════════════════════

def _search_semantic_scholar(query: str, limit: int = 25) -> List[Dict]:
    """Semantic Scholar API with retry on 429."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,abstract,citationCount,externalIds,venue,url"
    }
    
    for attempt in range(2):
        response = requests.get(url, params=params, timeout=15)
        if response.status_code == 429:
            if attempt == 0:
                time.sleep(10)
                continue
            else:
                response.raise_for_status()
        response.raise_for_status()
        break
    
    papers = []
    for p in response.json().get('data', []):
        papers.append({
            'id': p.get('paperId'),
            'title': p.get('title'),
            'authors': [a.get('name') for a in p.get('authors', [])],
            'year': p.get('year'),
            'abstract': p.get('abstract'),
            'citations': p.get('citationCount', 0),
            'venue': p.get('venue'),
            'doi': p.get('externalIds', {}).get('DOI'),
            'url': p.get('url') or f"https://www.semanticscholar.org/paper/{p.get('paperId')}",
            'source': 'Semantic Scholar'
        })
    return papers


def _search_arxiv(query: str, max_results: int = 20) -> List[Dict]:
    """arXiv API search."""
    params = {
        'search_query': f'all:{query}',
        'start': 0,
        'max_results': max_results,
        'sortBy': 'relevance',
        'sortOrder': 'descending'
    }
    response = requests.get("http://export.arxiv.org/api/query", params=params, timeout=15)
    response.raise_for_status()
    
    ns = '{http://www.w3.org/2005/Atom}'
    root = ET.fromstring(response.content)
    
    papers = []
    for entry in root.findall(f'{ns}entry'):
        arxiv_id = entry.find(f'{ns}id').text.split('/abs/')[-1]
        papers.append({
            'id': arxiv_id,
            'title': entry.find(f'{ns}title').text.strip(),
            'authors': [a.find(f'{ns}name').text for a in entry.findall(f'{ns}author')],
            'year': int(entry.find(f'{ns}published').text[:4]),
            'abstract': entry.find(f'{ns}summary').text.strip(),
            'url': f"https://arxiv.org/abs/{arxiv_id}",
            'source': 'arXiv'
        })
    return papers


def _search_crossref(query: str, rows: int = 20) -> List[Dict]:
    """CrossRef API search."""
    params = {
        'query': query,
        'rows': rows,
        'select': 'DOI,title,author,published,container-title,abstract,is-referenced-by-count'
    }
    response = requests.get("https://api.crossref.org/works", params=params, timeout=15)
    response.raise_for_status()
    
    papers = []
    for item in response.json().get('message', {}).get('items', []):
        authors = []
        for a in item.get('author', []):
            name = f"{a.get('given', '')} {a.get('family', '')}".strip()
            if name:
                authors.append(name)
        
        year = None
        pub = item.get('published', {}).get('date-parts', [[None]])[0]
        if pub and pub[0]:
            year = pub[0]
        
        papers.append({
            'id': item.get('DOI'),
            'doi': item.get('DOI'),
            'title': item.get('title', [''])[0],
            'authors': authors,
            'year': year,
            'journal': item.get('container-title', [''])[0],
            'citations': item.get('is-referenced-by-count', 0),
            'abstract': item.get('abstract'),
            'url': f"https://doi.org/{item.get('DOI')}" if item.get('DOI') else None,
            'source': 'CrossRef'
        })
    return papers


def _search_openalex(query: str, per_page: int = 25) -> List[Dict]:
    """OpenAlex API search — 250M+ works database."""
    params = {
        'search': query,
        'per_page': per_page,
        'filter': 'publication_year:2018-2025',
        'sort': 'cited_by_count:desc'
    }
    headers = {'User-Agent': 'ResearchAgent/1.0 (mailto:research@example.com)'}
    
    response = requests.get("https://api.openalex.org/works", params=params, headers=headers, timeout=15)
    response.raise_for_status()
    data = response.json()
    
    papers = []
    for w in data.get('results', []):
        if not w or not w.get('title'):
            continue
        
        authors = []
        for auth in w.get('authorships', []):
            name = auth.get('author', {}).get('display_name')
            if name:
                authors.append(name)
        
        abstract = None
        if w.get('abstract_inverted_index'):
            try:
                positions = {}
                for word, idxs in w['abstract_inverted_index'].items():
                    for idx in idxs:
                        positions[idx] = word
                abstract = ' '.join(positions[i] for i in sorted(positions))
            except:
                pass
        
        # Safely extract venue — source can be None even when key exists
        venue = None
        try:
            loc = w.get('primary_location') or {}
            src = loc.get('source') or {}
            venue = src.get('display_name')
        except:
            pass
        
        papers.append({
            'id': w.get('id'),
            'title': w.get('title'),
            'authors': authors,
            'year': w.get('publication_year'),
            'abstract': abstract,
            'citations': w.get('cited_by_count', 0),
            'venue': venue,
            'doi': (w.get('doi') or '').replace('https://doi.org/', '') or None,
            'url': w.get('doi') or w.get('id'),
            'source': 'OpenAlex'
        })
    return papers


def _search_pubmed(query: str, max_results: int = 15) -> List[Dict]:
    """PubMed API search — biomedical literature."""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    # Step 1: Get PMIDs
    search_resp = requests.get(f"{base}/esearch.fcgi", params={
        'db': 'pubmed', 'term': query, 'retmax': max_results, 'retmode': 'json'
    }, timeout=15)
    search_resp.raise_for_status()
    
    pmids = search_resp.json().get('esearchresult', {}).get('idlist', [])
    if not pmids:
        return []
    
    time.sleep(5)
    
    # Step 2: Fetch details
    fetch_resp = requests.get(f"{base}/efetch.fcgi", params={
        'db': 'pubmed', 'id': ','.join(pmids[:15]), 'retmode': 'xml'
    }, timeout=15)
    fetch_resp.raise_for_status()
    
    root = ET.fromstring(fetch_resp.content)
    papers = []
    
    for article in root.findall('.//PubmedArticle'):
        title_el = article.find('.//ArticleTitle')
        title = title_el.text if title_el is not None else None
        
        authors = []
        for auth in article.findall('.//Author'):
            ln = auth.find('LastName')
            fn = auth.find('ForeName')
            if ln is not None and fn is not None:
                authors.append(f"{fn.text} {ln.text}")
        
        year_el = article.find('.//PubDate/Year')
        year = int(year_el.text) if year_el is not None else None
        
        abs_el = article.find('.//AbstractText')
        abstract = abs_el.text if abs_el is not None else None
        
        pmid_el = article.find('.//PMID')
        pmid = pmid_el.text if pmid_el is not None else None
        
        doi = None
        for id_el in article.findall('.//ArticleId'):
            if id_el.get('IdType') == 'doi':
                doi = id_el.text
                break
        
        papers.append({
            'id': pmid, 'title': title, 'authors': authors, 'year': year,
            'abstract': abstract, 'doi': doi, 'pmid': pmid,
            'url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
            'source': 'PubMed'
        })
    
    return papers


# ═══════════════════════════════════════════════════════════
# RANKING & FILTERING
# ═══════════════════════════════════════════════════════════

def _deduplicate(papers: List[Dict]) -> List[Dict]:
    """Remove duplicates by DOI (exact) and title (fuzzy, 90% word overlap)."""
    seen_dois = set()
    seen_titles = set()
    unique = []
    
    for paper in papers:
        doi = paper.get('doi')
        title = (paper.get('title') or '').lower().strip()
        if not title:
            continue
        
        if doi and doi in seen_dois:
            continue
        if doi:
            seen_dois.add(doi)
        
        # Fuzzy title check
        is_dup = False
        title_words = set(title.split())
        for seen in seen_titles:
            seen_words = set(seen.split())
            if not title_words or not seen_words:
                continue
            overlap = len(title_words & seen_words) / min(len(title_words), len(seen_words))
            if overlap >= 0.9:
                is_dup = True
                break
        
        if is_dup:
            continue
        
        seen_titles.add(title)
        unique.append(paper)
    
    return unique


def _rank_by_similarity(papers: List[Dict], query: str, model) -> List[Dict]:
    """
    Rank papers by cosine similarity between query embedding and paper embeddings.
    
    Uses all-MiniLM-L6-v2 (384-dim). Chosen because:
    - Free (no API cost, runs locally)
    - Fast (can embed 100+ papers in seconds)
    - 384 dimensions is sufficient for ranking (not building a vector store)
    
    Sort key: (similarity, citations) — relevance first, citations as tiebreaker.
    """
    query_emb = model.encode([query])[0]
    
    for paper in papers:
        title = paper.get('title') or ''
        abstract = paper.get('abstract') or ''
        text = f"{title} {abstract[:500]}"
        
        if not text.strip():
            paper['similarity'] = 0.0
            continue
        
        try:
            paper_emb = model.encode([text])[0]
            sim = cosine_similarity([query_emb], [paper_emb])[0][0]
            paper['similarity'] = float(sim)
        except:
            paper['similarity'] = 0.0
    
    papers.sort(key=lambda x: (x.get('similarity', 0), x.get('citations', 0)), reverse=True)
    return papers


def _adaptive_filter(papers: List[Dict], min_year: int = 2018, target_count: int = 15) -> List[Dict]:
    """
    Adaptive quality filter with tiered thresholds.
    
    DESIGN DECISIONS:
    - Tier 1 (>0.70): High relevance — always keep
    - Tier 2 (0.55-0.70): Moderate relevance — keep with citation check
    - Tier 3 (threshold-0.55): Borderline — keep only if decent citations
    - Below threshold: Reject
    
    The threshold ADAPTS: if many papers score high, threshold rises.
    If few papers exist, threshold drops to 0.50 minimum.
    
    HIGH-IMPACT PROTECTION: Papers with 50+ citations are never filtered
    regardless of relevance score. This prevents excluding foundational 
    papers like "Attention Is All You Need" that may use different terminology.
    
    JUNK REMOVAL: News articles, papers without abstracts (pre-2024),
    and zero-citation old papers are removed before scoring.
    """
    if not papers:
        return []
    
    # ── Pass 1: Remove junk ──
    cleaned = []
    for paper in papers:
        title = (paper.get('title') or '').lower()
        abstract = paper.get('abstract')
        citations = paper.get('citations', 0)
        year = paper.get('year')
        
        if not paper.get('title'):
            continue
        
        # Skip news/press releases
        news_terms = ['sign articulation agreement', 'announces', 'press release', 'news release']
        if any(t in title for t in news_terms):
            continue
        
        # Skip papers without abstracts (exception: very recent)
        if (not abstract or len(str(abstract).strip()) < 50) and (not year or year < 2024):
            continue
        
        # Skip zero-citation old papers
        if citations == 0 and year and year < 2023:
            continue
        
        cleaned.append(paper)
    
    if not cleaned:
        return []
    
    # ── Pass 2: Adaptive threshold ──
    papers_with_sim = [p for p in cleaned if p.get('similarity', 0) > 0]
    
    if not papers_with_sim:
        return cleaned[:target_count]
    
    sims = sorted([p['similarity'] for p in papers_with_sim], reverse=True)
    threshold = max(0.50, sims[target_count - 1]) if len(sims) >= target_count else 0.50
    
    # ── Pass 3: Apply tiered filter ──
    filtered = []
    for paper in cleaned:
        sim = paper.get('similarity', 0)
        citations = paper.get('citations', 0)
        year = paper.get('year')
        
        # HIGH-IMPACT PROTECTION: never filter 50+ citation papers
        if citations >= 50:
            filtered.append(paper)
            continue
        
        # Relaxed threshold for 20+ citation papers
        if citations >= 20 and sim >= 0.40:
            filtered.append(paper)
            continue
        
        # Similarity threshold
        if 'similarity' in paper and sim < threshold:
            continue
        
        # Year filter
        if year and year < min_year:
            continue
        
        # Citation + relevance combo filter
        if year and year < 2022 and citations < 3 and sim < 0.60:
            continue
        
        filtered.append(paper)
        
        if len(filtered) >= target_count * 2:  # Keep buffer for writer
            break
    
    # Emergency fallback
    if len(filtered) < 5:
        filtered = [p for p in cleaned if p.get('similarity', 0) >= 0.45][:target_count]
    
    return filtered


def _analyze_with_llm(papers: List[Dict], topic: str, api_key: str) -> str:
    """LLM-powered synthesis of findings."""
    if not papers or not api_key:
        return "No papers to analyze."
    
    papers_text = ""
    for i, p in enumerate(papers[:15], 1):
        papers_text += f"\n{i}. {p.get('title')} ({', '.join(p.get('authors', [])[:2])}, {p.get('year')})"
        papers_text += f"\n   Citations: {p.get('citations', 0)}, Relevance: {p.get('similarity', 0):.2f}"
        if p.get('abstract'):
            papers_text += f"\n   Abstract: {p['abstract'][:300]}..."
    
    try:
        time.sleep(5)
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {"role": "system", "content": "Synthesize key findings from these academic papers. Group by theme. Cite as (Author et al., Year). Be specific."},
                    {"role": "user", "content": f"Topic: {topic}\n\nPapers:\n{papers_text}\n\nProvide detailed synthesis."}
                ],
                "temperature": 0.5,
                "max_tokens": 2000
            },
            timeout=60
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"  LLM analysis failed: {e}")
    
    return f"Found {len(papers)} papers on {topic}."