# PATCH — Project Guidelines

These guidelines govern all code, documentation, and contributions to the PATCH project.
Every contributor and automated tool must follow these rules.

---

## 1. Architecture Principles

- **Attachable, not invasive.** PATCH never modifies the base LLM. It operates through embedding injection or KV prefix insertion.
- **Frozen models only.** The target LLM weights are never updated. Only PATCH components (encoder, selector) are trainable.
- **Three attachment layers.** All runtime integration must go through one of: (A) `inputs_embeds` injection, (B) prefix KV cache injection, (C) external service API.
- **Model-agnostic.** No code path may assume a specific LLM architecture. Adapter logic must be behind abstract interfaces.

---

## 2. Code Standards

### 2.1 Language and Runtime

- **Python 3.10+** is the sole runtime language.
- **PyTorch** is the tensor framework. No TensorFlow, JAX, or mixed backends.
- Type annotations are required on all public functions and class attributes.

### 2.2 Style

- Follow [PEP 8](https://peps.python.org/pep-0008/) with a line length of **100 characters**.
- Use **ruff** as the linter and formatter. Configuration lives in `pyproject.toml`.
- Use **mypy** for static type checking in strict mode.
- Import order: stdlib → third-party → local, enforced by ruff's isort rules.

### 2.3 Comments

- **Do not write obvious comments.** Code should be self-explanatory through naming and structure.
- Comments are allowed only when:
  - The *why* is non-obvious (algorithmic choices, workarounds, constraints).
  - A public API docstring is needed (one-liner for simple functions, NumPy-style for complex ones).
- Never commit commented-out code. Delete it.

### 2.4 Naming

- Classes: `PascalCase`
- Functions and variables: `snake_case`
- Constants: `UPPER_SNAKE_CASE`
- Private members: single leading underscore `_name`
- Avoid abbreviations except widely understood ones (`kv`, `llm`, `dim`, `idx`).

### 2.5 File Organization

- One class per file when the class is the primary export.
- Related small utilities may share a file.
- Every package directory must have an `__init__.py` that explicitly exports the public API.

---

## 3. Project Structure

```
src/patch/
├── __init__.py          # Public API surface
├── config.py            # All configuration dataclasses
├── encoder/             # Patch encoder models
│   ├── __init__.py
│   ├── base.py          # Abstract encoder interface
│   └── patch_encoder.py # Default encoder implementation
├── selector/            # Span selection logic
│   ├── __init__.py
│   ├── base.py          # Abstract selector interface
│   ├── rule_based.py    # Regex/heuristic selector
│   └── model_based.py   # Learned classifier selector
├── prompt/              # Prompt assembly
│   ├── __init__.py
│   └── builder.py       # Hybrid prompt construction
├── runtime/             # LLM runtime adapters
│   ├── __init__.py
│   ├── base.py          # Abstract adapter interface
│   └── huggingface.py   # HuggingFace Transformers adapter
├── cache/               # Semantic caching
│   ├── __init__.py
│   └── patch_cache.py   # In-memory patch token cache
└── training/            # Distillation training
    ├── __init__.py
    └── distillation.py  # Teacher-student training loop
```

Tests mirror this structure under `tests/`.

---

## 4. Testing

- **pytest** is the test framework.
- Every public class and function must have corresponding tests.
- Tests must be deterministic. Seed all random operations.
- Use fixtures for shared setup. Keep test functions focused on one behavior.
- Test file naming: `test_<module>.py`.
- Mocks over real models in unit tests. Use `torch.randn` for fake embeddings/weights.
- Target: **90%+ line coverage** on all non-training modules.
- Run tests before every commit: `pytest tests/`.

---

## 5. API Design

- The public API must be importable from `patch` directly:
  ```python
  from patch import PatchEncoder, SpanSelector, PromptBuilder, PatchConfig
  ```
- All configuration goes through dataclasses defined in `config.py`. No loose kwargs.
- Methods that return tensors must document their shape in the docstring.
- Errors must raise specific exception types, not bare `Exception`.

---

## 6. Tensor Conventions

- Batch dimension is always first: `[batch, ...]`.
- Patch tokens shape: `[batch, num_patches, d_model]`.
- Token embeddings shape: `[batch, seq_len, d_model]`.
- All tensors follow the target LLM's dtype and device unless explicitly converted.

---

## 7. Git and Contribution

- Branch naming: `feature/<name>`, `fix/<name>`, `refactor/<name>`.
- Commit messages: imperative mood, under 72 characters. Example: `Add rule-based span selector`.
- One logical change per commit.
- All PRs must pass linting, type checking, and tests before merge.
- No force-pushes to `main`.

---

## 8. Dependencies

- Keep dependencies minimal. Every new dependency must be justified.
- Core: `torch`, `transformers`, `numpy`. Nothing else without discussion.
- Dev tools: `pytest`, `pytest-cov`, `ruff`, `mypy`.
- Optional extras are separated in `pyproject.toml` under `[project.optional-dependencies]`.

---

## 9. Performance

- Encoding must not be the bottleneck. Profile before optimizing.
- Cache patch tokens aggressively when context is reused.
- Prefer batched operations over loops.
- Never copy tensors unnecessarily. Use views and in-place operations where safe.

---

## 10. What We Do Not Do

- We do not modify LLM weights.
- We do not invent new tokenizers.
- We do not add features beyond the current scope without a design discussion.
- We do not ship code without tests.
- We do not write comments that restate what the code does.
