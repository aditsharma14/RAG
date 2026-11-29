# Adaptive RAG with LangGraph: Groq + Hugging Face + Tavily

This folder builds an **Adaptive RAG** graph. Instead of sending every question through the same pipeline, the graph first **analyses the question** and picks a path: answer from the vector store, or answer from the web. On the vector-store path it also **checks its own work** (retrieval grading, hallucination check, answer check) and retries when something is wrong.

Adaptive RAG = **(1) query analysis** + **(2) active / self-corrective RAG**.

| Question type | Route | What happens |
|---|---|---|
| Related to the index (agents, prompt engineering, adversarial attacks) | `vectorstore` | Retrieve → grade chunks → generate → check hallucination → check answer, with rewrite and retry |
| Unrelated to the index (sports, general knowledge) | `web_search` | Tavily search → generate → check hallucination → check answer |

```
AdaptiveRAG/
├── code.ipynb     # Notebook: router → FAISS / Tavily → graders → generate → self-reflection loop
└── readme.md      # This file
```

---

## 1. Core Concepts

### Why "adaptive"?
| Approach | Problem |
|---|---|
| Single-step RAG | Fast, but wrong on questions the index cannot answer |
| Multi-step RAG | Accurate, but wasteful for simple questions |
| **Adaptive RAG** | A router decides per question which path is worth running |

### The graph

```
START ──route_question──┬─► web_search ──► generate ──┐
                        │                              │
                        └─► retrieve ─► grade_documents ─┬─► generate ──┤
                                ▲                        │              │
                                │                        └─► transform_query
                                └──────────────────────────────┘      │
                                                                       ▼
 generate ──► useful ──► END
          ├─► not supported ──► generate   (hallucination: try again)
          └─► not useful ─────► transform_query ──► retrieve
```

| Node | Job |
|---|---|
| `retrieve` | FAISS search with the question |
| `grade_documents` | Grades each chunk for relevance, keeps only the `yes` chunks |
| `transform_query` | Rewrites the question for better vector-store retrieval |
| `web_search` | Tavily search (3 results), merged into one `Document` |
| `generate` | Answers from the documents and counts the attempt in `retries` |

| Edge function | Decision |
|---|---|
| `route_question` (from START) | Router LLM → `web_search` or `vectorstore` |
| `decide_to_generate` | No relevant chunks left → `transform_query`, otherwise → `generate` |
| `grade_generation_v_documents_and_question` | `useful` / `not useful` / `not supported` (see below) |

### Self-reflection after `generate`

```
generation ──► grounded in the documents? ──no──► "not supported"  → generate again
                       │
                      yes
                       ▼
              answers the question? ──no──► "not useful"  → rewrite question, retrieve again
                       │
                      yes
                       ▼
                    "useful"  → END
```

### Graph state

| Field | Written by | Used for |
|---|---|---|
| `question` | Caller; `transform_query` rewrites it | Retrieval, grading, answer |
| `documents` | `retrieve`, `grade_documents`, `web_search` | Context for `generate` |
| `generation` | `generate` | The answer |
| `retries` | `generate` | Counts generations to stop endless loops |

### Design choices

| Choice | Reason |
|---|---|
| `Literal["vectorstore", "web_search"]` in `RouteQuery` | The router can only return a valid route |
| `with_structured_output(...)` for the router and all graders | Every decision is a small Pydantic object, not free text |
| `GRADER_MODEL = "openai/gpt-oss-120b"` for the hallucination grader | `gpt-oss-20b` marked correct answers as "not grounded" every time and the graph looped |
| Lenient hallucination prompt (paraphrase is fine) | Only clear contradictions or invented claims count as hallucination |
| `MAX_RETRIES = 3` and the `retries` counter | After 3 generations the current answer is returned; the graph can never loop forever |
| `try/except` around both graders | A Groq `tool_use_failed` error causes a retry (hallucination grader) or accepts the answer (answer grader) instead of crashing |
| Empty-generation check | `gpt-oss` models sometimes return an empty answer; the graph generates again |
| `web_search` returns `[Document(...)]` | `documents` is always a list, so `format_docs` works on both paths |
| Answer prompt written in the notebook | The original `hub.pull("rlm/rag-prompt")` needs the LangChain Hub; this has no extra dependency |

---

## 2. Setup

### API keys
`.env` in the repository root:

```env
groq_api=your_groq_api_key
tavily_api=your_tavily_api_key
```

Cell 1 copies these into `GROQ_API_KEY` and `TAVILY_API_KEY`. The embeddings run locally, so no Hugging Face key is needed.

### Packages
`langchain-groq`, `langchain-huggingface`, `sentence-transformers`, `langchain-community`, `langchain-text-splitters`, `faiss-cpu`, `langgraph`, `tavily-python`, `python-dotenv`, `beautifulsoup4`, `tiktoken`.

---

## 3. Notebook Walkthrough

| Cell | Content | Saved output |
|---|---|---|
| 1 | Environment: loads `.env`, sets `GROQ_API_KEY`, `TAVILY_API_KEY` | none |
| 2 | **Index**: `all-MiniLM-L6-v2` embeddings, 3 Lilian Weng blog posts (agents, prompt engineering, adversarial attacks), 500-token chunks with 50 overlap, FAISS retriever | embedding weights loading |
| 3 | **Router**: `RouteQuery` + `question_router` (`GROQ_MODEL = "openai/gpt-oss-20b"`) | `"Who won the Cricket world cup 2023"` → `web_search`; `"What are the types of agent memory?"` → `vectorstore` |
| 4 | **Retrieval grader**: `GradeDocuments` (`yes` / `no`) | `"agent memory"`, 2nd chunk → `binary_score='no'` |
| 5 | **Generate**: RAG prompt, `format_docs`, `rag_chain` | Short answer on short-term and long-term agent memory |
| 6 | **Hallucination grader** (`GRADER_MODEL`) | `binary_score='yes'` |
| 7 | **Answer grader** | `binary_score='yes'` |
| 8 | **Question rewriter** | `"agent memory"` → `"How do AI agents store, retrieve, and update memory to maintain context across interactions?"` |
| 9 | **Web search tool**: `TavilySearchResults(k=3)` | deprecation warning (see Troubleshooting) |
| 10 | **Graph state** with `retries` | none |
| 11 | **Nodes**: `retrieve`, `generate`, `grade_documents`, `transform_query`, `web_search` | none |
| 12 | **Edges**: `route_question`, `decide_to_generate`, `grade_generation_v_documents_and_question`, `MAX_RETRIES` | none |
| 13 | **Build graph** and `workflow.compile()` | none |
| 14 | **Diagram**: `draw_mermaid_png()` and the Mermaid text | graph image |
| 15 | **Run** two questions | see next section |

---

## 4. What the Saved Outputs Show

### Run 1: `"What is machine learning"` → web search

```
ROUTE QUESTION TO WEB SEARCH → WEB SEARCH → GENERATE
→ GROUNDED IN DOCUMENTS → ADDRESSES QUESTION → END
```

The router sent a general question to Tavily, the answer passed both checks on the first attempt.

### Run 2: `"What is agent memory"` → vector store

```
ROUTE QUESTION TO RAG → RETRIEVE → 4 chunks graded (3 relevant, 1 not)
→ GENERATE → GROUNDED → ADDRESSES QUESTION → END
```

The grader dropped one off-topic chunk; the answer (short-term memory = in-context learning, long-term memory = external vector store) passed both checks.

### Bugs found while building this

| Problem | Cause | Fix |
|---|---|---|
| `404 model_not_found` | `llama-3.3-70b-versatile` is not available on this Groq account | Use `openai/gpt-oss-20b` through one `GROQ_MODEL` variable |
| `NameError: generation` | The Generate and Hallucination cells were missing | Run the cells in order |
| `GraphRecursionError` | The `gpt-oss-20b` hallucination grader said "not grounded" every time, so `generate` looped | Bigger grader model, lenient prompt, `MAX_RETRIES` |
| `400 tool_use_failed` | An empty generation made the grader ask a question instead of calling its tool | Empty-answer check and `try/except` around the graders |

---

## 5. End-to-End Data Flow

```
 {"question": ...}
        │
        ▼
 route_question ── router LLM ──┬── "web_search" ──► web_search ── Tavily(3) ──► [Document]
                                │                                                   │
                                └── "vectorstore" ──► retrieve ── FAISS ──► docs    │
                                                          │                         │
                                                          ▼                         │
                                                  grade_documents (keep "yes")      │
                                                    │            │                  │
                                         none relevant        some relevant         │
                                                    │            │                  │
                                                    ▼            ▼                  ▼
                                           transform_query ──► retrieve        generate ◄─┘
                                                                                   │
                                                                                   ▼
                                                              hallucination grader / answer grader
                                                                │          │            │
                                                           not supported  not useful   useful
                                                           (generate)   (rewrite)       (END)
```

---

## 6. Limitations and Next Steps

| Limitation | Effect | Possible improvement |
|---|---|---|
| Only two routes | Questions that need both sources are sent to one | Add routes (for example "answer directly without retrieval") |
| Web results are not graded | Off-topic web content can reach the answer | Run the retrieval grader on web documents too |
| Hallucination check on 20b is unreliable | Needs `gpt-oss-120b`, which has stricter Groq rate limits | Keep the grader model configurable via `GRADER_MODEL` |
| Retry cap returns the last answer, even if it failed a check | A weak answer can be returned after 3 attempts | Return a "could not verify" message instead |
| Knowledge base is downloaded on every run | Slow, and fails without internet | Save the FAISS index with `vectorstore.save_local(...)` |
| `retries` counts generations, not rewrites | A rewrite loop with no relevant chunks is only stopped by `recursion_limit` | Count `transform_query` calls as well |

---

## 7. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `404 model_not_found` | The model is not enabled on your Groq account. Change `GROQ_MODEL` / `GRADER_MODEL`. |
| `429` rate limit | `gpt-oss-120b` has lower free-tier limits. Set `GRADER_MODEL` to `openai/gpt-oss-20b`; `MAX_RETRIES` still stops loops. |
| `400 tool_use_failed` | The model did not call the structured-output tool. The graph handles this in the edge function; re-run if it persists. |
| `GraphRecursionError` | Too many loop steps. Check the graders' decisions in the printed `---DECISION---` lines; raise `recursion_limit` only if needed. |
| Graph does not change after editing an edge | The compiled graph holds the old function. Re-run the build-graph cell. |
| `NameError: app` | The build-graph cell has not been run. |
| `LangChainDeprecationWarning` for `TavilySearchResults` | Harmless. Use `from langchain_tavily import TavilySearch` to remove it. |
| `USER_AGENT environment variable not set` | Harmless warning from `WebBaseLoader`; set `os.environ["USER_AGENT"]`. |
| Graph image does not render | `draw_mermaid_png()` needs internet. Use `print(app.get_graph().draw_mermaid())`. |
