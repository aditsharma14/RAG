# Cache-Augmented Generation (CAG): Groq + Hugging Face + FAISS

This folder builds **CAG**: before the LLM does any work, the system checks whether the same (or a very similar) question was answered before. If it was, the saved answer is returned at once. If not, the full RAG pipeline runs and the new answer is saved for next time.

Two versions are built:

| Version | Cache key | Matches |
|---|---|---|
| **Simple CAG** | The exact question text (a Python `dict`) | Only identical strings |
| **Advanced CAG** (LangGraph) | The question's **embedding** (a FAISS index) | Questions with the same meaning, in different words |

```
CAG/
├── code.ipynb     # Notebook: dict cache → semantic cache graph (FAISS + Groq)
└── readme.md      # This file
```

> **Note:** the term "CAG" is also used for preloading documents into the model's context and reusing the precomputed KV cache. This module implements the other meaning: a **response cache** (question → answer), as in the course notes.

---

## 1. Core Concepts

### Why cache?
| Without cache | With cache |
|---|---|
| Every repeated question costs LLM tokens and time | A repeated question is answered from memory |
| Latency is 0.5–3 s per call | Latency is a few milliseconds |

### Simple CAG

```
query ──► in Model_Cache? ──yes──► return saved response            (HIT)
                │
                no
                ▼
          llm.invoke(query) ──► save in Model_Cache ──► return      (MISS)
```

`Model_Cache = {question: response}`. The weakness: `"can you give me 500 words on langgraph?"` and `"give me 500 words on langgraph?"` mean the same thing but are different strings, so the second one is a miss.

### Advanced CAG: the graph

```
START ──► normalize_query ──► semantic_cache_lookup ──┬── HIT  ──► respond_from_cache ──────────────► END
                                                      │
                                                      └── MISS ──► retrieve ──► generate ──► cache_write ──► END
```

| Node | Job |
|---|---|
| `normalize_query` | Lowercase, remove `? ! .`, collapse spaces, so `"What is LangGraph ?"` becomes `"what is langgraph"` |
| `semantic_cache_lookup` | Searches the **cache index** for the closest earlier question; a HIT if `distance <= CACHE_DISTANCE_THRESHOLD` |
| `respond_from_cache` | Does nothing; the cached answer is already in the state |
| `retrieve` | Searches the **knowledge-base index** (`k=4`) |
| `generate` | Answers with the retrieved documents and `[doc-i]` citations |
| `cache_write` | Saves `normalized question → answer` (with a timestamp) in the cache index |

### Two separate FAISS indexes

| | `QA_CACHE` | `RAG_STORE` |
|---|---|---|
| Holds | Earlier **questions** (answers are in the metadata) | The **documents** (4 demo sentences) |
| Used by | `semantic_cache_lookup`, `cache_write` | `retrieve` |
| Starts | **Empty** | Filled |

### Graph state

| Field | Written by | Used for |
|---|---|---|
| `question` | Caller | The prompt sent to the LLM |
| `normalized_question` | `normalize_query` | Cache lookup, retrieval, cache key |
| `context_docs` | `retrieve` | Context for `generate` |
| `answer` | `generate` or `semantic_cache_lookup` | The result |
| `citations` | `generate` (`[doc-i]`) or the cache (`(cache)`) | Shows where the answer came from |
| `cache_hit` | `semantic_cache_lookup` | Routing |

### Design choices

| Choice | Reason |
|---|---|
| `faiss.IndexFlatL2` and distance as the score | Lower distance = more similar. HIT when `dist <= 0.45` |
| `CACHE_DISTANCE_THRESHOLD = 0.45` | Tuned from printed distances (see section 4) |
| Guard `QA_CACHE.index.ntotal == 0` | FAISS cannot search an empty index, so the first question goes straight to a MISS |
| `normalize_query` removes punctuation and extra spaces | The original only lowercased, so `"What is LangGraph ?"` and `"What is LangGraph?"` could differ |
| `CACHE_TTL_SEC` (0 = off) | Optional expiry for cached answers |
| `print("[cache] closest ... distance=...")` | Shows the distance of the best match, which is needed to tune the threshold |
| `query in Model_Cache` in the simple cache | A safe membership test instead of `.get(query)` truthiness |
| `ask()` helper and `thread_cfg` outside `if __name__ == "__main__"` | The same cells work in a notebook and a script |
| `MemorySaver` checkpointer | Keeps per-thread state; the cache itself is separate and shared |
| `ChatGroq` and `HuggingFaceEmbeddings` | Replace OpenAI; embeddings run locally |

---

## 2. Setup

### API keys
`.env` in the repository root:

```env
groq_api=your_groq_api_key
```

Cell 1 copies it into `GROQ_API_KEY`. Embeddings run locally, so no Hugging Face key is needed.

### Packages
`langchain-groq`, `langchain-huggingface`, `langchain-community`, `sentence-transformers`, `faiss-cpu`, `langgraph`, `python-dotenv`.

---

## 3. Notebook Walkthrough

| Cell | Content | Saved output |
|---|---|---|
| 1 | LLM: `ChatGroq(model="openai/gpt-oss-20b", temperature=0)` | the model object |
| 2 | `Model_Cache = {}` | none |
| 3 | `cache_model(query)` with HIT/MISS messages and timing | none |
| 4 | `"hi"` twice | MISS 0.77 s, then HIT 0.00 s |
| 5 | `"can you give me 500 words on langgraph?"` twice, then `"give me 500 words on langgraph?"` | MISS 3.07 s, HIT 0.00 s, **MISS** 2.48 s |
| 6 | Imports (LangGraph, FAISS, `langchain_huggingface`, `langchain_groq`) | `langchain-community` deprecation warning |
| 7 | Config: `CACHE_DISTANCE_THRESHOLD = 0.45`, `RETRIEVE_TOP_K = 4`, `CACHE_TOP_K = 3`, `CACHE_TTL_SEC = 0` | none |
| 8 | `RAGState` | none |
| 9 | Embeddings and the empty `QA_CACHE` | the FAISS object |
| 10 | `RAG_STORE` (4 sentences) and the Groq `LLM` | the model object |
| 11 | The six nodes | none |
| 12 | Graph wiring and `app = graph.compile(checkpointer=MemorySaver())` | the compiled graph |
| 13 | Diagram (`draw_mermaid_png()`) | graph image |
| 14 | `ask(...)` with four questions | see section 4 |

---

## 4. What the Saved Outputs Show

### Simple CAG

| Call | Result | Time |
|---|---|---|
| `"hi"` | MISS | 0.77 s |
| `"hi"` | **HIT** | 0.00 s |
| `"can you give me 500 words on langgraph?"` | MISS | 3.07 s |
| `"can you give me 500 words on langgraph?"` | **HIT** | 0.00 s |
| `"give me 500 words on langgraph?"` | **MISS** | 2.48 s |

The last call is the weakness of an exact-match cache: the meaning is the same, the words are not, so the LLM ran again.

### Advanced CAG

| Question | Closest cached question | Distance | Result | Time |
|---|---|---|---|---|
| `What is LangGraph ?` | (cache empty) | none | MISS: retrieve, generate, save. Citations `[doc-1]` to `[doc-4]` | 0.86 s |
| `Explain about LangGraph ?` | `what is langgraph` | **0.251** | **HIT**, same answer, citations `(cache)` | 0.01 s |
| `Explain about LangGraph agents ?` | `what is langgraph` | 0.686 | MISS: a new, longer answer using all four documents | 0.45 s |
| `Explain about agents in Langgraph ?` | `explain about langgraph agents` | **0.103** | **HIT**, the answer written for the previous question | 0.01 s |

This is the semantic cache doing its job: two paraphrases were answered from the cache in about 10 ms instead of a full retrieve and generate. A distance of 0.686 for the "agents" question was above the 0.45 threshold, so the system correctly treated it as a different question.

### Observations

| Observation | Meaning |
|---|---|
| The threshold of 0.45 separates 0.251 (HIT) from 0.686 (MISS) | The printed distances show a clear gap here, but only four questions were tested |
| The cache stores only the **normalized question** | `"What is LangGraph ?"` and `"what is langgraph"` are the same entry |
| The cache is not tied to the `thread_id` | An answer saved in one chat is reused by every chat |
| Cached answers keep the citations of the original (`(cache)`) | The `[doc-i]` markers in the answer text still refer to documents that are not shown in this response |

---

## 5. End-to-End Data Flow

```
 {"question": "Explain about LangGraph ?"}
        │
        ▼
 normalize_query ──► "explain about langgraph"
        │
        ▼
 semantic_cache_lookup ── QA_CACHE (FAISS L2) ── closest earlier question + distance
        │
        ├── distance <= 0.45 ──► answer = metadata["answer"], citations = ["(cache)"]
        │                              │
        │                              ▼
        │                       respond_from_cache ──► END
        │
        └── otherwise (or cache empty)
                 │
                 ▼
          retrieve ── RAG_STORE (FAISS, k=4) ──► context_docs
                 │
                 ▼
          generate ── Groq LLM + [doc-i] context ──► answer, citations
                 │
                 ▼
          cache_write ── QA_CACHE.add_texts(question, metadata={answer, ts}) ──► END
```

---

## 6. Limitations and Next Steps

| Limitation | Effect | Possible improvement |
|---|---|---|
| The threshold is a guess | Too high returns a wrong answer for a different question; too low makes the cache useless | Test with more question pairs and tune the value |
| Cache is in RAM | Everything is lost when the kernel restarts | `QA_CACHE.save_local(...)` and `FAISS.load_local(...)` |
| One shared cache for all threads | One user's answer is returned to another user | Add the user or `thread_id` to the cache metadata and filter on it |
| Answers never go stale | The knowledge base can change while old answers stay | Use `CACHE_TTL_SEC`, or clear the cache when documents change |
| Only the question is compared | A follow-up such as "and the second one?" gets the wrong cached answer | Do not cache conversation-dependent questions |
| The cache is not pruned | The index grows with every new question | Limit its size, or remove old entries |
| Tiny knowledge base | Only 4 demo sentences | Index real documents, or put [AdaptiveRAG](../AdaptiveRAG/readme.md) or [CorrectiveRAG](../CorrectiveRAG/readme.md) behind the cache |

---

## 7. Troubleshooting

| Problem | Cause and fix |
|---|---|
| A paraphrase is a MISS | Its distance is above the threshold. Look at the printed `[cache] closest ... distance=...` and raise `CACHE_DISTANCE_THRESHOLD` slightly |
| A different question gets a cached answer | The threshold is too high. Lower it (for example to 0.3) |
| The first question always misses | Expected: the cache starts empty |
| FAISS error on the very first question | The empty-index guard (`QA_CACHE.index.ntotal == 0`) is missing |
| Cache is empty after restarting the kernel | It lives in RAM. Save it with `save_local` |
| `404 model_not_found` | The model is not on your Groq account. Change `GROQ_MODEL` |
| `LangChainDeprecationWarning` for `langchain_community` | Harmless; FAISS still comes from `langchain_community.vectorstores` |
| Graph image does not render | `draw_mermaid_png()` needs internet. Use `print(app.get_graph().draw_mermaid())` |
