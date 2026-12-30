"""Evaluation topics: a spread of fields, breadths and recency so the agent's
database choice and coverage are tested, not just one domain."""

DATASET_NAME = "multi-agent-researcher-topics"

TOPICS = [
    "transformer architectures for protein structure prediction",
    "retrieval-augmented generation for reducing hallucination in large language models",
    "CRISPR base editing off-target effects",
    "graph neural networks for traffic forecasting",
    "large language model agents for software engineering tasks",
    "federated learning under non-IID client data",
    "microplastics exposure and human health outcomes",
    "diffusion models for medical image segmentation",
    "carbon capture with metal-organic frameworks",
    "evaluation methods for LLM-as-a-judge reliability",
    "remote work and employee productivity",
    "quantum error correction with surface codes",
]


# Well-known papers a good review of each topic should find, as distinctive title
# fragments (matched case-insensitively, ignoring punctuation). These are widely
# cited landmark papers, not a complete list: missing one is a signal to look at,
# not proof of a bad review. Topics without a confident list are left out.
KEY_PAPERS: dict[str, list[str]] = {
    "transformer architectures for protein structure prediction": [
        "highly accurate protein structure prediction with alphafold",
        "evolutionary-scale prediction of atomic-level protein structure with a language model",
        "accurate prediction of protein structures and interactions using a three-track neural network",
    ],
    "retrieval-augmented generation for reducing hallucination in large language models": [
        "retrieval-augmented generation for knowledge-intensive nlp tasks",
        "self-rag: learning to retrieve, generate, and critique",
    ],
    "CRISPR base editing off-target effects": [
        "programmable editing of a target base in genomic dna without double-stranded dna cleavage",
        "programmable base editing of a",
        "cytosine base editor generates substantial off-target single-nucleotide variants",
    ],
    "graph neural networks for traffic forecasting": [
        "diffusion convolutional recurrent neural network",
        "spatio-temporal graph convolutional networks: a deep learning framework for traffic forecasting",
        "graph wavenet for deep spatial-temporal graph modeling",
    ],
    "large language model agents for software engineering tasks": [
        "swe-bench: can language models resolve real-world github issues",
        "swe-agent: agent-computer interfaces enable automated software engineering",
    ],
    "federated learning under non-IID client data": [
        "communication-efficient learning of deep networks from decentralized data",
        "federated optimization in heterogeneous networks",
        "scaffold: stochastic controlled averaging for federated learning",
        "federated learning with non-iid data",
    ],
    "diffusion models for medical image segmentation": [
        "medsegdiff",
    ],
    "evaluation methods for LLM-as-a-judge reliability": [
        "judging llm-as-a-judge with mt-bench and chatbot arena",
    ],
    "remote work and employee productivity": [
        "does working from home work",
    ],
    "quantum error correction with surface codes": [
        "surface codes: towards practical large-scale quantum computation",
        "suppressing quantum errors by scaling a surface code logical qubit",
    ],
}
