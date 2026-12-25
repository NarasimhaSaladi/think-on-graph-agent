<div align="center">

# Think-on-Graph Agent

**An LLM agent that answers questions by walking a knowledge graph, and shows the path it took.**

A Python and Neo4j implementation of the ideas in [Think-on-Graph (ICLR 2024)](https://arxiv.org/abs/2307.07697).

![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-knowledge_graph-4581C3?logo=neo4j&logoColor=white)
![Azure OpenAI](https://img.shields.io/badge/Azure_OpenAI-GPT--4o-0078D4)
![Groq](https://img.shields.io/badge/Groq-Llama-F55036)
[![Paper](https://img.shields.io/badge/arXiv-2307.07697-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2307.07697)
![Status](https://img.shields.io/badge/status-prototype-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Why](#why-walk-a-graph) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Output](#what-you-get-back) · [Status](#status-and-known-issues) · [Credits](#credits)

</div>

## Why walk a graph?

An LLM answering from memory can be wrong with nothing to check. This agent starts from entities in your question, follows real relationships in a Neo4j graph, and returns the triples it used next to the answer, so a person can check them.

| | LLM alone | This agent |
|---|---|---|
| Source of facts | Model weights | Your Neo4j graph |
| Evidence | None | The path of triples, each path with a score |
| Updating knowledge | Retrain or re-prompt | Edit the graph |

The final answer is still written by an LLM, so check it against the returned paths.

## How it works

```mermaid
flowchart TD
    Q["Question"] --> X["Extract entities<br/>LLM"]
    X --> M["Match to graph nodes<br/>exact name, then fuzzy"]
    M --> R["Explore relations<br/>score and prune"]
    R --> E["Explore entities<br/>score and prune"]
    E --> P["Keep the top N paths"]
    P --> S{"Enough to answer?<br/>LLM"}
    S -->|"No, go one hop deeper"| R
    S -->|"Yes, or depth limit"| A["Answer + reasoning paths"]
    G[("Neo4j")] -.-> M
    G -.-> R
    G -.-> E

    classDef io fill:#1f3a5f,color:#e6f1ff,stroke:#58a6ff
    classDef llm fill:#33235c,color:#efe6ff,stroke:#a371f7
    classDef walk fill:#4a2a10,color:#ffe8d6,stroke:#f0883e
    classDef store fill:#173d24,color:#dcffe4,stroke:#3fb950
    class Q,A io
    class X,S llm
    class M,R,E,P walk
    class G store
```

This is the intended design. Parts of the loop do not behave this way yet: see [Status and known issues](#status-and-known-issues).

| Phase | What happens | Code |
|---|---|---|
| **1. Initialize** | Pull entity names from the question and match them to graph nodes | [`entity_extractor.py`](tog/pipeline/entity_extractor.py), [`entity_mapper.py`](tog/pipeline/entity_mapper.py) |
| **2. Explore** | From the end of each path, find relations and then entities, score them and prune | [`relation_explorer.py`](tog/pipeline/relation_explorer.py), [`entity_explorer.py`](tog/pipeline/entity_explorer.py) |
| **3. Reason** | Ask the LLM whether the paths are enough, then write the answer from them | [`exploration_loop.py`](tog/pipeline/exploration_loop.py), [`tog.py`](tog/tog.py) |

<details>
<summary><b>Detailed phase diagrams</b></summary>

**Initialization**

![Initialization: extract topic entities, match them to the graph, get initial triples](assets/image.png)

**Exploration**

![Exploration: search and prune relations, then entities, until the depth limit](assets/image-1.png)

**Reasoning**

![Reasoning: the LLM judges whether the paths are enough, then answers](assets/image-2.png)

</details>

## Quick start

**You need:** Python 3.10+, an Azure OpenAI deployment, and a Neo4j database with the APOC plugin (used for fuzzy name matching).

```bash
git clone https://github.com/NarasimhaSaladi/think-on-graph-agent.git
cd think-on-graph-agent
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install neo4j openai groq python-dotenv fuzzywuzzy pyyaml pydantic tenacity
```

Create a `.env` file in the project root:

```ini
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
```

**Graph format:** every node needs `id` and `name` properties, and every relationship needs a unique `id`.

Run this from the project root, because prompts are loaded by relative path:

```python
from tog.tog import ToG
from tog.llms import AzureOpenAILLM
from tog.kgs import Neo4jKnowledgeGraph

# model_name is your Azure deployment name
explorer = ToG(llm=AzureOpenAILLM(model_name="gpt-4o"), kg=Neo4jKnowledgeGraph())

result = explorer.explore_and_answer("What is Omnigon?", max_iterations=3, max_paths=5)
print(result["answer"])
```

`max_iterations` limits the depth (default 5) and `max_paths` limits how many paths are kept (default 9). For Groq, use `GroqLLM` with a Llama model and set `GROQ_API_KEY`.

## What you get back

```python
{
    "success": True,
    "answer": "...",
    "paths": [
        {
            "triples": [
                {
                    "subject":   {"id": "...", "name": "...", "type": "..."},
                    "predicate": {"id": "...", "type": "..."},
                    "object":    {"id": "...", "name": "...", "type": "..."},
                }
            ],
            "confidence_score": 0.85,
        }
    ],
}
```

The first triple in each path is the starting entity, so its `predicate` is `None`. `confidence_score` comes from the LLM's relevance scores. It is not a calibrated probability.

## Status and known issues

This is a prototype. It has no benchmark results of its own yet, and the only automated test is a placeholder.

- **Stops after one hop.** The check looks for `SUFFICIENT` in the reply, which also matches `INSUFFICIENT`.
- **Drops the strongest path.** When there are more than `max_paths` paths, `TopNPaths` removes the highest score instead of the lowest.
- **Relations are not scored.** `RelationExplorer` reads a missing `prompt_params` attribute, so it falls back to the first relations found.
- **Incoming relationships do not advance.** Following an edge backwards returns the starting entity instead of its neighbour.
- **The Streamlit demo does not start.** `tog/demo/main.py` imports `create_sidebar_config` from the wrong module.

For published results of the method, see the [paper](https://arxiv.org/abs/2307.07697). They were not reproduced here.

## Project layout

| Path | Contents |
|---|---|
| `tog/tog.py` | `ToG`, the main entry point |
| `tog/pipeline/` | Entity extraction and mapping, exploration, the reasoning loop |
| `tog/llms/`, `tog/kgs/` | Azure OpenAI and Groq clients, Neo4j access |
| `tog/models/`, `tog/prompts/` | Entities, relations, paths and prompt templates |
| `tog/demo/` | Streamlit interface |
| `KGBuilder/` | Builds a graph from text with an LLM or spaCy |

## Credits

A two-person project by [Akhilesh Malthi](https://github.com/AkhileshMalthi) and [Narasimha Saladi](https://github.com/NarasimhaSaladi), forked from [AkhileshMalthi/think-on-graph-agent](https://github.com/AkhileshMalthi/think-on-graph-agent).

Based on [*Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph*](https://arxiv.org/abs/2307.07697) (Sun et al., ICLR 2024).

## License

MIT. See [LICENSE](LICENSE).
