# PATCH &mdash; Latent Context Patching

**Compress long prompts into reusable latent prefixes that inject into any LLM &mdash; without modifying or retraining the base model.**

PATCH sits between your application and the LLM. It reads the prompt, decides what can be compressed, encodes that portion into a small set of continuous *patch tokens*, and hands the LLM a much shorter input that behaves like the original.

The base model stays frozen. You train only a lightweight encoder via distillation.

---

## The Problem

Every token in a prompt costs money, memory, and latency. Long system prompts, retrieved documents, and chat histories are re-sent on every request, even when the model only needs the last question. Most of those tokens carry background context the model could understand from a compressed representation.

| Without PATCH | With PATCH |
|---|---|
| Full prompt sent every time | Background compressed once, cached, reused |
| Token cost scales linearly with context | Effective tokens = patch tokens + verbatim only |
| KV cache grows with every token | KV cache proportional to effective tokens |
| Latency increases with prompt length | Latency proportional to effective tokens |
| Redundant context re-processed each call | Semantic cache eliminates re-encoding |

## Before & After

Real numbers from the included example (`examples/basic_usage.py`), using a 164-token business document with a question at the end:

| Configuration | Original | Effective | Reduction | Collapse Factor |
|---|:---:|:---:|:---:|:---:|
| No compression (baseline) | 164 | 164 | 0% | 1.0x |
| Default selector | 164 | 69 | 57.9% | 2.4x |
| Strict selector | 164 | 36 | 78.0% | 4.6x |
| Strict + aggressive | 164 | 22 | **86.6%** | **7.5x** |
| Strict + maximum | 164 | 15 | **90.9%** | **10.9x** |
| Cached (any repeat) | 164 | 0 | **100%** | &infin; |

*Effective tokens = patch tokens (P) + verbatim tokens (V). The LLM only sees effective tokens.*

---

## How It Works

PATCH has four stages that run in sequence:

```
Input prompt
    |
    v
[1. Span Selector]     -- Splits text into VERBATIM (keep) and COMPRESSIBLE (encode)
    |
    v
[2. Patch Encoder]     -- Compresses compressible spans into K patch tokens
    |
    v
[3. Prompt Builder]    -- Assembles [patch_tokens | verbatim_tokens] into a hybrid prompt
    |
    v
[4. Runtime Adapter]   -- Injects the hybrid prompt into the target LLM via inputs_embeds
    |
    v
LLM generates as usual
```

The **Span Selector** uses regex patterns (or a learned classifier) to decide which parts of the input must remain as literal tokens (questions, code blocks, IDs) and which parts can be compressed (background paragraphs, retrieved documents, system instructions).

The **Patch Encoder** is a small cross-attention network. It uses learned query tokens to attend over the compressible embeddings and produce a fixed-size output `[batch, num_patches, d_model]`, regardless of how long the input was.

The **Prompt Builder** concatenates patch tokens with the verbatim token embeddings.

The **Runtime Adapter** feeds the combined embeddings to the LLM using `inputs_embeds`, replacing the normal token ID input.

---

## Installation

```bash
pip install -e .
```

For development (tests, linting, type checking):

```bash
pip install -e ".[dev]"
```

**Requirements:** Python 3.10+, PyTorch 2.0+, Transformers 4.36+.

---

## Quick Start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from patch import PatchConfig, PatchEncoder, RuleBasedSelector, PatchStats

# 1. Load your model
model = AutoModelForCausalLM.from_pretrained("your-model")
tokenizer = AutoTokenizer.from_pretrained("your-model")

# 2. Configure PATCH to match the model
config = PatchConfig(
    d_model=model.config.hidden_size,
    adaptive_patches=True,
    compression_level="aggressive",  # "balanced" | "aggressive" | "maximum"
)

# 3. Select what stays verbatim
selector = RuleBasedSelector.from_preset("strict")
result = selector.select(long_document + "\n" + user_question)

# 4. Encode compressible text into patch tokens (text in, patches out)
encoder = PatchEncoder(config)
patch_tokens = encoder.encode_text(
    text=" ".join(result.compressible_spans),
    tokenizer=tokenizer,
    embedding_layer=model.get_input_embeddings(),
)
# patch_tokens shape: [1, num_patches, d_model]

# 5. Check your savings
stats = PatchStats(
    original_tokens=1000,
    patch_tokens=patch_tokens.size(1),
    verbatim_tokens=12,
)
print(f"Reduction: {stats.reduction_ratio:.1%}")    # e.g. 86.6%
print(f"Collapse:  {stats.collapse_factor:.1f}x")   # e.g. 7.5x
```

For lower-level control, `encoder.encode(embeddings)` accepts pre-computed `[batch, seq_len, d_model]` tensors directly.

---

## Attaching PATCH to Your LLM

PATCH attaches to any model where you can feed continuous embeddings instead of token IDs. The core mechanism is `inputs_embeds` injection: PATCH replaces the normal token embedding input with a shorter sequence of `[patch_tokens | verbatim_embeds]`, and the model generates as if it received the full prompt.

### HuggingFace Transformers (Built-in Adapter)

The built-in `HuggingFaceAdapter` works with any `AutoModelForCausalLM` that supports `inputs_embeds`. This covers the majority of open-weight models available today:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from patch import (
    HuggingFaceAdapter,
    PatchConfig,
    PatchEncoder,
    RuleBasedSelector,
)

# Any HuggingFace causal LM that supports inputs_embeds
model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.3")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.3")

# Configure PATCH to match the model's hidden size
config = PatchConfig(
    d_model=model.config.hidden_size,
    adaptive_patches=True,
    compression_level="aggressive",
)

# Select and encode
selector = RuleBasedSelector.from_preset("strict")
result = selector.select(context + "\nWhat is the answer?")

encoder = PatchEncoder(config)
patch_tokens = encoder.encode_text(
    text=" ".join(result.compressible_spans),
    tokenizer=tokenizer,
    embedding_layer=model.get_input_embeddings(),
)

verbatim_ids = tokenizer(
    " ".join(result.verbatim_spans),
    return_tensors="pt",
)["input_ids"]

# Generate
adapter = HuggingFaceAdapter(model, tokenizer)
output = adapter.generate(
    patch_tokens=patch_tokens,
    token_ids=verbatim_ids,
    max_new_tokens=128,
)
print(output[0])
```

### Custom Adapter (Other Runtimes)

For runtimes not covered by the built-in adapter, subclass `BaseAdapter`. The only requirement is that your runtime exposes a way to feed embeddings directly to the model's forward pass:

```python
from patch import BaseAdapter
import torch

class MyRuntimeAdapter(BaseAdapter):
    def __init__(self, client):
        self.client = client

    def generate(
        self,
        patch_tokens: torch.Tensor,    # [batch, num_patches, d_model]
        token_ids: torch.Tensor,        # [batch, seq_len]
        max_new_tokens: int = 128,
        **kwargs,
    ) -> list[str]:
        verbatim_embeds = self.client.embed(token_ids)
        combined = torch.cat([patch_tokens, verbatim_embeds], dim=1)
        return self.client.generate(
            inputs_embeds=combined,
            max_new_tokens=max_new_tokens,
        )
```

### Runtime Compatibility

| Runtime | Attachment Method | Status |
|---|---|---|
| HuggingFace Transformers | `inputs_embeds` | **Built-in adapter** |
| vLLM | `inputs_embeds` | Experimental &mdash; requires runtime support for embedding injection, not all model backends expose it |
| SGLang | `inputs_embeds` | Experimental &mdash; depends on model-specific embedding injection support |
| llama.cpp / llama-cpp-python | `llama_eval_embd` | Experimental &mdash; embedding evaluation API exists but is not stable across all model architectures |
| TensorRT-LLM | Custom plugins | Experimental &mdash; possible via custom plugin, not a built-in workflow |
| OpenAI API | Text / token IDs only | **Not compatible** |
| Anthropic API | Text / token IDs only | **Not compatible** |
| Google Gemini API | Text / token IDs only | **Not compatible** |

**Why cloud APIs don't work:** PATCH produces continuous-valued embedding vectors, not discrete tokens. Cloud APIs that only accept text or token IDs cannot receive these embeddings. PATCH requires direct access to the model's embedding layer, which means self-hosted or open-weight models.

---

## Selector Presets

The selector decides what text stays verbatim. Different presets are tuned for different use cases:

| Preset | Keeps Verbatim | Best For |
|---|---|---|
| `strict` | Questions only (`?`) | Maximum compression, RAG pipelines |
| `default` | Questions, code blocks, constants, long numbers | General purpose |
| `code` | Questions, code blocks, definitions, keywords | Code-heavy prompts |
| `rag` | Questions, constants | Retrieval-augmented generation |

```python
# Use a preset
selector = RuleBasedSelector.from_preset("strict")

# Or define custom patterns
from patch import SelectorConfig
selector = RuleBasedSelector(SelectorConfig(
    verbatim_patterns=[r"\?$", r"```", r"^IMPORTANT:"]
))
```

### Demotion

When even the default selector keeps too much verbatim, you can force-compress all but the last N verbatim spans:

```python
result = selector.select(text)
result = result.demote_weakest_verbatim(keep_last_n=1)  # Keep only the final question
result = result.consolidate()  # Merge adjacent compressible spans
```

---

## Compression Levels

Control how aggressively PATCH compresses by choosing a compression level:

| Level | Patches per Segment | Reduction (demo)* | Use Case |
|---|:---:|:---:|---|
| `balanced` | 4 | 60&ndash;78% | Best fidelity, safe default |
| `aggressive` | 2 | 80&ndash;87% | Good balance of compression and quality |
| `maximum` | 1 | 88&ndash;91% | Maximum savings, long background documents |

*\*Measured on the included RAG-style examples. Actual reduction depends on how much of your input is compressible (redundancy, document length, verbatim ratio). Prompts with more background context and less verbatim content will see higher reduction.*

```python
config = PatchConfig(
    d_model=768,
    adaptive_patches=True,
    compression_level="aggressive",  # or "balanced", "maximum"
)
```

The adaptive system scales patch count logarithmically with the compressible input length. Longer documents get proportionally better compression.

---

## Semantic Caching

When the same context appears again (e.g., a system prompt sent on every request), PATCH can skip encoding entirely:

```python
from patch import PatchCache

cache = PatchCache()

# First call: encode and cache
patch_tokens = encoder.encode(embeddings)
cache.put(context_text, patch_tokens)

# Subsequent calls: instant lookup
cached = cache.get(context_text)
if cached is not None:
    patch_tokens = cached  # Zero encoding cost
```

The cache uses SHA-256 text hashing with LRU eviction (default: 1024 entries).

---

## Training the Encoder

PATCH trains via distillation: a frozen teacher LLM processes the full prompt, and a frozen student LLM processes the patched prompt. Only the encoder weights update.

```python
from patch import DistillationTrainer, DistillationConfig, PatchEncoder, PatchConfig

config = PatchConfig(d_model=model.config.hidden_size, num_patches=64)
encoder = PatchEncoder(config)

trainer = DistillationTrainer(
    encoder=encoder,
    teacher_model=model,      # Frozen: sees full prompt
    student_model=model,      # Frozen: sees patched prompt
    config=DistillationConfig(
        learning_rate=1e-4,
        logit_weight=1.0,     # KL divergence on output logits
        hidden_weight=0.5,    # MSE on hidden states
    ),
)

# Training loop
for batch in dataloader:
    result = trainer.train_step(
        full_embeddings=batch["full_embeddings"],
        verbatim_embeddings=batch["verbatim_embeddings"],
        compressible_embeddings=batch["compressible_embeddings"],
    )
    print(f"Loss: {result.loss:.4f}")
```

The loss has two components:
- **Logit matching** (KL divergence): the student's output distribution should match the teacher's.
- **Hidden state matching** (MSE): intermediate representations should align.

---

## What PATCH Is Not

- **Not a new tokenizer.** PATCH works with the target model's existing tokenizer.
- **Not a new architecture.** The base LLM stays completely unchanged.
- **Not a replacement for foundation models.** PATCH is an add-on that makes them cheaper to run.

---

## Project Structure

```
src/patch/
  __init__.py              # Public API
  config.py                # PatchConfig, SelectorConfig, PatchStats, presets
  encoder/
    base.py                # BaseEncoder (abstract)
    patch_encoder.py       # Cross-attention encoder network
  selector/
    base.py                # Span, SpanKind, SelectionResult, BaseSelector
    rule_based.py          # Regex pattern matching selector
    model_based.py         # Learned classifier selector
  prompt/
    builder.py             # PromptBuilder (assembles hybrid prompts)
  runtime/
    base.py                # BaseAdapter (abstract)
    huggingface.py         # HuggingFaceAdapter (inputs_embeds injection)
  cache/
    patch_cache.py         # LRU semantic cache
  training/
    distillation.py        # DistillationTrainer

tests/                     # 92 tests covering all modules
examples/
  basic_usage.py           # Demonstrates all compression levers
```

---

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

---

## License

PATCH uses a dual-license model:

| Component | License | Rationale |
|---|---|---|
| Core runtime, encoder, adapters, training | **BSL 1.1** &rarr; Apache 2.0 on 2028-02-07 | Protects against hosted-service competition while allowing production use |
| SDKs, client utilities, examples | **Apache 2.0** (immediately) | No friction for integrators |

**What you can do:**
- Use PATCH in your own products and internal systems (production use is explicitly allowed by the Additional Use Grant).
- Embed PATCH inside your application to compress prompts &mdash; this is permitted.
- Modify, fork, and redistribute under the BSL terms.
- Use any SDK or client code under Apache 2.0 with no restrictions.

**What you cannot do:**
- Offer PATCH's compression pipeline itself as a standalone hosted or managed service that third parties consume directly (e.g., "PATCH-as-a-Service").

**After the Change Date (2028-02-07):** the core automatically converts to Apache 2.0 and all restrictions are removed.

For commercial licensing inquiries (enterprise support, custom terms, or hosted-service use), contact the maintainers.

See [LICENSE](LICENSE) (BSL 1.1) and [LICENSE-APACHE](LICENSE-APACHE) (Apache 2.0) for full terms.
