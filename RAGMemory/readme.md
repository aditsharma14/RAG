# RAG with Persistent Memory (LangGraph): Groq + Hugging Face

This folder builds a **conversational RAG** system that remembers the chat. Retrieval is a **tool**: the LLM decides on its own whether a question needs a vector-store lookup. A **checkpointer** saves the conversation per `thread_id`, so follow-up questions such as *"look up common ways of doing **it**"* are understood.

Two versions of the same idea are built:

| Version | How | Retrievals per question |
|---|---|---|
| **Graph** (steps 1–3 written by hand) | `query_or_respond` → `tools` → `generate` | At most one |
| **ReAct agent** (`create_agent`) | The LLM loops: think, call tool, read result, think again | As many as it needs |

```
RAGMemory/
├── code.ipynb     # Notebook: FAISS over one blog post → retrieve tool → graph + memory → ReAct agent
└── readme.md      # This file
```

---

## 1. Core Concepts

### Retrieval as a tool
In plain RAG, every question is retrieved first. Here the retriever is a tool the LLM may call:

```
"Hello"                       → no tool call → direct reply
"What is task decomposition?" → tool call retrieve(query) → answer from retrieved text
```

This is the **Agentic RAG** pattern: the model chooses whether and how to retrieve.

### The graph

```
START ──► query_or_respond ──tools_condition──► tools ──► generate ──► END
                │
                └── (no tool call) ─────────────────────────────────► END
```

| Node | Job |
|---|---|
| `query_or_respond` | `llm.bind_tools([retrieve])`; the reply is either a direct answer or a tool call |
| `tools` | `ToolNode([retrieve])` runs the call and adds a `ToolMessage` with the retrieved text |
| `generate` | Builds a system prompt from the latest `ToolMessage`s and answers with the conversation as context |

`tools_condition` is a ready-made edge: last message has a tool call → `"tools"`, otherwise `END`.

### State and memory

| Piece | Role |
|---|---|
| `MessagesState` | Ready-made state with one field, `messages`. New messages are **appended**, never overwritten |
| `MemorySaver` | Checkpointer: saves the state after every step, in RAM |
| `thread_id` in `config` | The chat session ID. **Same ID = same memory; new ID = fresh chat** |
| `graph.get_state(config)` | Returns the saved messages of a thread |

### What `generate` does
1. Walks backwards through `messages` and collects the latest consecutive `ToolMessage`s (the retrieved context).
2. Puts that context in a system prompt ("answer in at most three sentences, say you don't know if unsure").
3. Keeps only human, system and **tool-call-free** AI messages as history, so earlier tool calls do not confuse the model.
4. Calls the LLM.

### Design choices

| Choice | Reason |
|---|---|
| `@tool(response_format="content_and_artifact")` | `retrieve` returns `(text, docs)`. Without this setting the whole tuple would become one string |
| `from langchain_core.tools import tool` | Current import path (the old `langchain.agents.tool` is gone) |
| `msg.content` for each `ToolMessage` in `generate` | The original code named these `doc` although they are messages |
| `ChatGroq(model="openai/gpt-oss-20b")` | Same model as the other modules; supports tool calling |
| `all-MiniLM-L6-v2` embeddings | Runs locally, no API key |
| `bs4.SoupStrainer` in `WebBaseLoader` | Keeps only title, header and post body; menu and footer text never reach the index |
| Chunks of 1000 characters, 200 overlap | A sentence is not cut off between two chunks |
| `ask(text)` helper | One function instead of a repeated streaming loop |

---

## 2. Setup

### API keys
`.env` in the repository root:

```env
groq_api=your_groq_api_key
```

Cell 1 copies it into `GROQ_API_KEY`. Embeddings run locally.

### Packages
`langchain`, `langchain-groq`, `langchain-huggingface`, `langchain-community`, `langchain-text-splitters`, `sentence-transformers`, `faiss-cpu`, `langgraph`, `python-dotenv`, `beautifulsoup4`.

---

## 3. Notebook Walkthrough

| Cell | Content | Saved output |
|---|---|---|
| 1 | LLM: `ChatGroq(model="openai/gpt-oss-20b", temperature=0)` | the model object |
| 2 | Embeddings: `HuggingFaceEmbeddings` | the embeddings object |
| 3 | Load the blog post *LLM Powered Autonomous Agents* | `(1, 43047)`: 1 document, 43,047 characters |
| 4 | Split into 1000/200 chunks | `63` chunks |
| 5 | FAISS vector store | `Vector store created with 63 vectors` |
| 6 | The `retrieve` tool (`similarity_search`, `k=2`) | none |
| 7 | Imports and `query_or_respond` | none |
| 8 | `tools = ToolNode([retrieve])` | none |
| 9 | `generate` | none |
| 10 | Build the graph with `MemorySaver` | none |
| 11 | Diagram (`draw_mermaid_png()`) | graph image |
| 12 | Chat: `"Hello"`, `"What is Task Decomposition?"`, `"Can you look up some common ways of doing it?"` on `thread_id="abc123"` | see section 4 |
| 13 | Conversation history from `graph.get_state(config)` | the three exchanges |
| 14 | `create_react_agent` (deprecated, shows a warning) | deprecation warning |
| 15 | `create_agent` with a new `MemorySaver` | none |
| 16 | Multi-step question on `thread_id="def234"` | see section 4 |

---

## 4. What the Saved Outputs Show

### Graph run (`thread_id="abc123"`)

| Question | Tool call? | Result |
|---|---|---|
| `"Hello"` | No | `"Hello! How can I help you today?"` |
| `"What is Task Decomposition?"` | **No** | A generic definition (breaking a big task into sub-tasks), not from the blog post |
| `"Can you look up some common ways of doing it?"` | Yes: `retrieve("common methods of task decomposition work breakdown structure agile decomposition chain of thought tree of thoughts")` | Five methods from the blog: prompt-based decomposition, human-in-the-loop, LLM+P, Chain-of-Thought, Tree-of-Thoughts |

**Memory works:** the third question says "it" and the retrieval query contains "task decomposition". The model understood "it" from the thread history.

### ReAct agent run (`thread_id="def234"`)

Question: *"What is the standard method for Task Decomposition? Once you get the answer, look up common extensions of that method."*

| Step | What happened |
|---|---|
| 1 | `retrieve("extensions of Work Breakdown Structure")` |
| 2 | `retrieve("extensions of Work Breakdown Structure standard method task decomposition extensions")` |
| 3 | Final answer: a table of CoT, Tree-of-Thoughts, LLM+P, Self-Consistency, prompt variants and human-in-the-loop |

The agent made **two retrievals** for one message, which the fixed graph cannot do.

### Two things to notice

| Observation | Meaning |
|---|---|
| The question "What is Task Decomposition?" was answered **without** retrieval | The LLM chose to answer from its own knowledge. The answer is not wrong, but it is not grounded in the blog post. Retrieval is optional in this design |
| The agent searched for "Work Breakdown Structure", a term that is not in the blog | The model brought in its own idea of the "standard method" and searched for that. The final table still draws on the blog (CoT, ToT, LLM+P) |

---

## 5. End-to-End Data Flow

```
 {"messages": [user message]}, config={"thread_id": ...}
        │
        ▼
 load saved messages for thread_id (MemorySaver)
        │
        ▼
 query_or_respond ── llm.bind_tools([retrieve]) ──┬── no tool call ──► reply ──► END
                                                  │
                                                  └── tool call
                                                         │
                                                         ▼
                                       tools ── retrieve(query) ── FAISS k=2 ──► ToolMessage
                                                         │
                                                         ▼
                                       generate ── system prompt + history ──► LLM ──► answer
                                                         │
                                                         ▼
                                       save state under thread_id ──► END
```

---

## 6. Limitations and Next Steps

| Limitation | Effect | Possible improvement |
|---|---|---|
| Retrieval is optional | In-domain questions can be answered from the model's memory, without the blog | Add a system prompt: "Always use `retrieve` for questions about the document" |
| No quality check | Irrelevant chunks or unsupported claims are not caught | Add grading and a hallucination check, as in [AdaptiveRAG](../AdaptiveRAG/readme.md) |
| `MemorySaver` lives in RAM | The chat is lost when the kernel restarts | Use a persistent checkpointer such as `SqliteSaver` |
| `k=2` | Very little context per search | Raise `k`, or let the agent search again (as the ReAct agent does) |
| History grows without limit | Long chats will hit Groq's token limit | Trim or summarise old messages |
| One blog post | Small knowledge base | Index more documents |
| Knowledge base is downloaded on every run | Slow, and fails without internet | Save the FAISS index with `vectorstore.save_local(...)` |

---

## 7. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `NameError: name 'tools' is not defined` | The `ToolNode` cell (cell 8) was not run before the graph-build cell. Run it first |
| `400 tool_use_failed` | The model did not produce a valid tool call. Set `GROQ_MODEL = "openai/gpt-oss-120b"` |
| `404 model_not_found` | The model is not available on your Groq account. Change `GROQ_MODEL` |
| `LangGraphDeprecatedSinceV10: create_react_agent ...` | Harmless warning. Use `from langchain.agents import create_agent` (cell 15) |
| Follow-up questions are not understood | A different `thread_id` was used. Reuse the same `config` |
| Agent loops or uses many tokens | Lower `k`, or pass `{"recursion_limit": 10}` in the config |
| Graph image does not render | `draw_mermaid_png()` needs internet. Use `print(graph.get_graph().draw_mermaid())` |
| `USER_AGENT environment variable not set` | Harmless warning from `WebBaseLoader`; set `os.environ["USER_AGENT"]` |
