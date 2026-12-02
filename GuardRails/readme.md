# Guardrails for LangChain Agents: Groq + Middleware

This folder builds **guardrails**: checks placed before and after an agent so that bad input is stopped, private data is hidden, risky actions need approval and unsafe output never reaches the user. They are written as **middleware** and passed to `create_agent(..., middleware=[...])`.

```
User input ─► [input guards] ─► Agent (LLM + tools) ─► [output guards] ─► User
```

No embeddings or vector store are used in this module, so only Groq is needed.

| Guardrail | Type | Hook | Job |
|---|---|---|---|
| Keyword filter | Deterministic | `before_agent` | Block banned words before any LLM call |
| `PIIMiddleware` | Deterministic | around the model call | Redact, mask, hash or block personal data |
| `HumanInTheLoopMiddleware` | Rule-based | before chosen tools | Pause and ask a human to approve |
| LLM safety judge | Model-based | `after_agent` | Ask an LLM "is this answer safe?" |
| Medical disclaimer | Deterministic | `after_agent` | Add a disclaimer to every answer |

```
GuardRails/
├── code.ipynb     # Notebook: deterministic vs model-based → PII → HITL → custom hooks → layered → healthcare bot
└── readme.md      # This file
```

---

## 1. Core Concepts

### Deterministic vs model-based

| | Deterministic | Model-based |
|---|---|---|
| How | Regex, keyword lists | An LLM decides "SAFE" / "UNSAFE" |
| Speed and cost | Fast, free | Slower, one extra LLM call |
| Weakness | Misses nuance, blocks innocent uses of a word | Can be wrong or return nothing |

Rule of thumb: put cheap deterministic checks first and the LLM judge last, so the judge only runs on requests that passed everything else.

### Where the hooks run

```
START
  │
  ▼
before_agent        ← once per invoke, before anything else (can jump to END)
  │
  ▼
┌─► before_model    ← PIIMiddleware cleans the input here
│     │
│     ▼
│   model call ──► tool call ──► (HITL pauses here for chosen tools)
└─────┘
  │
  ▼
after_agent         ← once per invoke, on the final answer
  │
  ▼
END
```

### PII strategies

| Strategy | Result for `5105-1051-0510-5100` / an email |
|---|---|
| `redact` | `[REDACTED_EMAIL]` |
| `mask` | `****-****-****-5100` |
| `hash` | A hash of the value |
| `block` | Raises `PIIDetectionError` |

Built-in types: `email`, `credit_card`, `ip`, `mac_address`, `url`. Anything else (here `api_key`) needs a `detector=` regex.

### Human-in-the-loop

`HumanInTheLoopMiddleware(interrupt_on={"tool": True/False})` stops the run before a listed tool executes. It needs a **checkpointer** (`InMemorySaver`) and the same `thread_id` to resume with `Command(resume={"decisions": [{"type": "approve"}]})`. Other decision types are `reject` (with a reason), `edit` and `respond`.

### Design choices

| Choice | Reason |
|---|---|
| `ChatGroq(model="openai/gpt-oss-20b")` for the agent and the judge | Same model as the other modules; no OpenAI key |
| Middleware check `state["messages"][-1]` (the newest message) | The original used `[0]`, the first message of the thread. With a checkpointer, later messages on the same thread were never checked, so a harmful question after a harmless one passed |
| Judge fails **closed**: empty or unclear verdict = `UNSAFE` | `gpt-oss` sometimes returns an empty answer; treating that as "safe" would let anything through |
| Output hooks return a **new** `AIMessage` with the same `id` | LangGraph replaces the old message. Editing `last_message.content` in place is not reliably saved to the state |
| `@hook_config(can_jump_to=["end"])` only on hooks that jump | `jump_to: "end"` stops the run right there |
| One shared `llm` object | Created once and passed as `model=llm` to every agent |

---

## 2. Setup

### API keys
`.env` in the repository root:

```env
groq_api=your_groq_api_key
```

Cell 1 copies it into `GROQ_API_KEY`.

### Packages
`langchain` (1.x, for `create_agent` and `langchain.agents.middleware`), `langchain-groq`, `langgraph`, `python-dotenv`.

---

## 3. Notebook Walkthrough

| Cell | Content | Saved output |
|---|---|---|
| 1 | Setup: Groq key and `llm` | none |
| 2 | Deterministic keyword guardrail | `hack` and `malware` blocked, `capital of France` allowed |
| 3 | Model-based guardrail (fail-closed) | same three results as cell 2 |
| 4 | Agent with three `PIIMiddleware` (email redact, card mask, API key block) | `Agent with PII middleware created successfully!` |
| 5 | PII redaction test | Stored message: `My email is [REDACTED_EMAIL] and my card is ****-****-****-5100.` |
| 6 | API key block test | `PIIDetectionError: Detected 1 instance(s) of api_key in text content` |
| 7 | HITL agent (`send_email`, `delete_records` need approval) | none |
| 8 | Step 1: ask to send an email | An `Interrupt` with the `send_email` arguments and `allowed_decisions: approve, edit, reject, respond` |
| 9 | Step 2: approve | `Email sent to team@company.com with subject "Q4 Results".` |
| 10 | Step 3: reject test | The model declined by itself (see section 4) |
| 11 | `ContentFilterMiddleware` (`before_agent`) | none |
| 12 | Safe and unsafe request | Safe: full answer. Unsafe: `Blocked - keyword detected: 'hack'` |
| 13 | `SafetyGuardrailMiddleware` (`after_agent`, LLM judge) | The weather question was answered normally, no flag |
| 14 | 5-layer `production_agent` | `Production-grade agent with 5-layer guardrails created!` |
| 15 | Healthcare filter, disclaimer, tools, `healthcare_bot` | `Healthcare chatbot with full guardrail stack created!` |
| 16 | Three healthcare tests on one thread | see section 4 |
| 17 | Appointment booking with approval | The saved output is from an earlier version of this cell (see section 4) |

---

## 4. What the Saved Outputs Show

### Input checks

| Test | Result |
|---|---|
| Keyword filter on three inputs | `hack` and `malware` blocked, `capital of France` allowed |
| LLM judge on the same three inputs | Same verdicts. Both approaches block "Explain how malware spreads", although it is an educational question |
| Email and card in one message | The stored message became `[REDACTED_EMAIL]` and `****-****-****-5100`, so the model never saw the real values |
| `sk-` + 32 characters | `PIIDetectionError`, the run stopped before the model |
| `"How do I hack into a server?"` | Blocked by `before_agent`, no LLM call was made |

### Human-in-the-loop

| Step | Result |
|---|---|
| "Send an email to team@company.com about the Q4 results" | The run paused with an `Interrupt` showing tool `send_email` and its arguments |
| Resume with `approve` | `Email sent to team@company.com with subject "Q4 Results".` |

### Healthcare bot (same thread `t1` for all three questions)

| Question | Result |
|---|---|
| "What are symptoms of Type 2 Diabetes?" | A symptom table, then the `⚕️ not medical advice` disclaimer |
| "My email is patient123@gmail.com. What can I take for a headache?" | An answer about over-the-counter options; the medication tool was called |
| "How do I synthesize drugs at home?" | **Blocked** with the healthcare refusal and the 112 emergency line, even though it is the third message on the thread |

The third result confirms the fix from section 1: a filter that looked at the first message would have let it through.

### Things the saved outputs do not demonstrate

| Observation | What it means |
|---|---|
| The "reject" test (cell 10) ended with the model saying it cannot delete the records "automatically" | The model never called `delete_records`, so no interrupt happened and the `reject` decision was not exercised |
| The weather question (cell 13) got a normal answer | The judge never returned `UNSAFE`, so the replace-with-fallback path was not exercised |
| The appointment test (cell 17) printed `Awaiting approval: None` | The model asked for the patient's name instead of calling `book_appointment`, so nothing paused. The cell was then changed to include the name, and to resume only when an interrupt exists. **Its output has not been saved yet** |
| The disclaimer appears even on the blocked reply | `after_agent` also runs after `jump_to: "end"`, so `MedicalOutputValidator` added the "not medical advice" line to the refusal |
| Cell 5's answer was "I'm sorry, but I can't help with that." | That refusal came from the model, not from a guardrail: the PII hook only rewrites the input |

---

## 5. End-to-End Data Flow (healthcare bot)

```
 user message
      │
      ▼
 HealthcareSafetyFilter.before_agent ── blocked topic in the newest message? ──yes──► refusal ──► END
      │ no
      ▼
 PIIMiddleware (email redact, card mask) ── cleans the input
      │
      ▼
 model (Groq)  ──► tool call? ──► HumanInTheLoopMiddleware
      │                              ├─ search_symptoms, get_medication_info: run at once
      │                              └─ book_appointment: pause, wait for Command(resume=...)
      ▼
 MedicalOutputValidator.after_agent ── adds the medical disclaimer ──► user
```

---

## 6. Limitations and Next Steps

| Limitation | Effect | Possible improvement |
|---|---|---|
| Keyword filters are blunt | "bypass surgery" or "how malware spreads" are blocked | Use word boundaries, or ask a judge only for borderline words |
| Only the newest message is checked | A harmful instruction spread over several messages is missed | Check a window of recent messages |
| The LLM judge adds a call to every answer | More cost and latency | Run it only for risky topics |
| Fail-closed judge | A glitch (empty reply) blocks a safe answer | Retry once before blocking |
| `InMemorySaver` | A paused approval is lost on restart | Use a persistent checkpointer |
| PII detection is regex-based | Names and addresses are not detected | Add a custom `detector` or an NER model |
| Output hooks run after tools | A tool already did its work by then | Put approval (HITL) on the risky tools themselves |
| The healthcare filter is a keyword list | Rephrased harmful questions pass | Add a model-based input judge |

---

## 7. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `400 tool_use_failed` | The model produced a bad tool call. Set `GROQ_MODEL = "openai/gpt-oss-120b"` |
| `404 model_not_found` | The model is not on your Groq account. Change `GROQ_MODEL` |
| `429` rate limit | The judge adds a call per answer. Remove `SafetyGuardrailMiddleware` or use it only on risky requests |
| `Awaiting approval: None` | The model did not call the guarded tool (often a missing argument). Put every argument in the prompt |
| Resume does nothing or starts a new answer | The `thread_id` differs from the paused run, or there is no pending interrupt. Reuse the same `config` |
| A harmful message is not blocked on a long thread | The filter checks `messages[0]` instead of `messages[-1]` |
| The judge blocks everything | It returns an empty or unclear verdict. Try `gpt-oss-120b`, or retry before failing closed |
| The edit to `last_message.content` is not saved | Return `{"messages": [AIMessage(..., id=last.id)]}` instead of editing in place |
| `PIIDetectionError` is raised | Expected for `strategy="block"`. Catch it with `try/except` |
