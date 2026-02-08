"""Basic PATCH usage demonstrating the core pipeline and compression strategies."""

import torch

from patch import (
    PatchCache,
    PatchConfig,
    PatchEncoder,
    PatchStats,
    RuleBasedSelector,
    SpanKind,
)


def run_scenario(
    name: str,
    selector: RuleBasedSelector,
    config: PatchConfig,
    text: str,
    demote: bool = False,
) -> None:
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    result = selector.select(text)
    if demote:
        result = result.demote_weakest_verbatim(keep_last_n=1)
    result = result.consolidate()

    for span in result.spans:
        label = "VERB" if span.kind == SpanKind.VERBATIM else "COMP"
        print(f"  [{label}] {span.text.strip()[:70]}")
    print(f"  Compressible ratio: {result.compressible_ratio:.0%}")

    original_tokens = len(text.split())
    compressible_tokens = len(" ".join(result.compressible_spans).split())
    num_patches = config.compute_num_patches(compressible_tokens)
    verbatim_tokens = max(1, len(" ".join(result.verbatim_spans).split()))

    encoder = PatchEncoder(PatchConfig(
        d_model=config.d_model,
        num_patches=num_patches,
        encoder_num_layers=config.encoder_num_layers,
        encoder_num_heads=config.encoder_num_heads,
        encoder_intermediate_size=config.encoder_intermediate_size,
    ))
    fake_embeddings = torch.randn(1, original_tokens, config.d_model)
    encoder.encode(fake_embeddings)

    stats = PatchStats(
        original_tokens=original_tokens,
        patch_tokens=num_patches,
        verbatim_tokens=verbatim_tokens,
    )
    print(f"  Original context:       {stats.original_tokens:>4} tokens")
    print(f"  PATCH semantic tokens:  {stats.patch_tokens:>4}")
    print(f"  Verbatim tokens:        {stats.verbatim_tokens:>4}")
    print("  --------------------------------")
    print(
        f"  Effective prompt tokens: {stats.effective_tokens:>4}"
        f" ({stats.patch_tokens}P + {stats.verbatim_tokens}V)"
    )
    print(f"  Token reduction:        {stats.reduction_ratio:.1%}")
    print(f"  Collapse factor:        {stats.collapse_factor:.1f}x")


def main() -> None:
    config = PatchConfig(
        d_model=64,
        num_patches=8,
        encoder_num_layers=2,
        encoder_num_heads=4,
        encoder_intermediate_size=128,
        adaptive_patches=True,
        patches_per_segment=4,
        min_patches=4,
    )

    short_context = (
        "The company was founded in 2015 and has grown to over 500 employees. "
        "They specialize in machine learning infrastructure and have offices "
        "in San Francisco, London, and Tokyo. Their primary product is a "
        "cloud-based platform for training and deploying ML models at scale. "
        "The platform supports PyTorch, TensorFlow, and JAX workloads. "
        "Revenue grew 150% year over year in 2024.\n"
        "What is the company's primary product?"
    )

    long_context = (
        "Annual Report 2024 - TechCorp International\n"
        "Executive Summary: TechCorp reported record revenue of $4.2B, "
        "representing a 35% increase year over year. The company expanded "
        "into 12 new markets across Asia-Pacific and Latin America. "
        "Headcount grew from 8,500 to 12,200 employees globally. "
        "The AI division launched three new products including CloudML Pro, "
        "DataPipe Enterprise, and AutoScale Runtime. "
        "R&D spending increased to $890M, focused on foundation model "
        "infrastructure and edge deployment capabilities. "
        "Customer retention rate remained strong at 94.2%. "
        "The board approved a $500M share buyback program. "
        "Key partnerships were established with major cloud providers. "
        "The company acquired two startups in the observability space "
        "for a combined $340M. Operating margins improved to 28.3% "
        "from 24.1% in the prior year. Free cash flow reached $1.1B. "
        "The platform now serves over 50,000 enterprise customers "
        "across 140 countries. Infrastructure uptime was 99.97%. "
        "The company plans to invest $1.2B in data center expansion "
        "in 2025, with new facilities in Singapore and Frankfurt.\n"
        "What were the key financial metrics for 2024?"
    )

    print("LEVER 1: Selector preset — 'strict' only keeps questions verbatim")
    run_scenario(
        "Default selector (short)",
        RuleBasedSelector(),
        config,
        short_context,
    )
    run_scenario(
        "Strict selector (short)",
        RuleBasedSelector.from_preset("strict"),
        config,
        short_context,
    )

    print("\n\nLEVER 2: demote_weakest_verbatim — force-compress all but the question")
    run_scenario(
        "Default + demote (short)",
        RuleBasedSelector(),
        config,
        short_context,
        demote=True,
    )

    print("\n\nLEVER 3: Longer context = higher reduction (adaptive K)")
    run_scenario(
        "Strict selector (long doc)",
        RuleBasedSelector.from_preset("strict"),
        config,
        long_context,
    )
    run_scenario(
        "RAG preset (long doc)",
        RuleBasedSelector.from_preset("rag"),
        config,
        long_context,
    )

    print("\n\nLEVER 4: Cache — zero cost on repeated context")
    cache = PatchCache()
    encoder = PatchEncoder(PatchConfig(d_model=config.d_model, num_patches=4))
    fake_emb = torch.randn(1, 50, config.d_model)
    tokens = encoder.encode(fake_emb)
    cache.put(long_context, tokens)
    hit = cache.get(long_context)
    print(f"  Cached: {hit is not None} — reuse = no encoding cost at all")

    print("\n\nLEVER 5: Compression level — balanced / aggressive / maximum")
    for level in ("balanced", "aggressive", "maximum"):
        level_config = PatchConfig(
            d_model=64,
            encoder_num_layers=2,
            encoder_num_heads=4,
            encoder_intermediate_size=128,
            adaptive_patches=True,
            compression_level=level,
            min_patches=2,
        )
        run_scenario(
            f"Strict + {level} (long doc)",
            RuleBasedSelector.from_preset("strict"),
            level_config,
            long_context,
        )


if __name__ == "__main__":
    main()
