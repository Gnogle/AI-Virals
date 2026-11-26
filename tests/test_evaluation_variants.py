from clipfinder.config import DEFAULTS
from clipfinder.evaluation.variants import (
    base_analysis_signature,
    load_variants,
    resolve_variant_config,
)


def test_builtin_trend_variants_share_the_same_base_analysis_signature() -> None:
    variants = load_variants("trends_off,trends_on", None)
    off = resolve_variant_config(DEFAULTS, variants["trends_off"])
    on = resolve_variant_config(DEFAULTS, variants["trends_on"])

    assert base_analysis_signature(off) == base_analysis_signature(on)


def test_builtin_signal_variants_select_legacy_and_opt_in_boost() -> None:
    variants = load_variants("signals_off,signals_on,signal_boost", None)

    off = resolve_variant_config(DEFAULTS, variants["signals_off"])
    on = resolve_variant_config(DEFAULTS, variants["signals_on"])
    boosted = resolve_variant_config(DEFAULTS, variants["signal_boost"])

    assert off["signals"]["enabled"] is False
    assert on["signals"]["enabled"] is True
    assert on["signals"]["analysis"]["scoring"] == "legacy"
    assert boosted["signals"]["analysis"]["scoring"] == "signal_boost"
    assert base_analysis_signature(on) != base_analysis_signature(off)


def test_base_affecting_variant_has_a_distinct_signature() -> None:
    base = resolve_variant_config(DEFAULTS, {})
    changed = resolve_variant_config(DEFAULTS, {"window_min": 5})

    assert base_analysis_signature(base) != base_analysis_signature(changed)


def test_custom_variants_accept_trend_aliases_and_model_names(tmp_path) -> None:
    path = tmp_path / "variants.yaml"
    path.write_text(
        "variants:\n  weighted:\n    trend_weight: 0.3\n    model: qwen-test\n    window_min: 5\n"
        "  fixed_google_anchor:\n    trends:\n      google_auto_anchor: false\n"
        "      google_anchor_term: Elden Ring\n",
        encoding="utf-8",
    )

    variants = load_variants("weighted,fixed_google_anchor", path)
    variant = variants["weighted"]
    effective = resolve_variant_config(DEFAULTS, variant)

    assert effective["trends"]["trend_weight"] == 0.3
    assert effective["llm_model"] == "qwen-test"
    assert effective["window_min"] == 5
    fixed_anchor = resolve_variant_config(DEFAULTS, variants["fixed_google_anchor"])
    assert fixed_anchor["trends"]["google_auto_anchor"] is False
    assert fixed_anchor["trends"]["google_anchor_term"] == "Elden Ring"