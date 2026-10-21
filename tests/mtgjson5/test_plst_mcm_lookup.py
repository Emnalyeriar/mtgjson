"""Tests for PipelineContext._build_plst_mcm_lookup.

Scryfall gives many The List (PLST) printings no Cardmarket ID. PLST numbers
carry the source set ("MH2-259") while Cardmarket's The List numbers the
product "259", and Cardmarket sells more List reprints unnumbered in the
Mystery Booster expansions, so the generic setCode + name + number join
cannot link them.
"""

from __future__ import annotations

import polars as pl

from mtgjson5.data.context import PipelineContext

THE_LIST = 3494
MYSTERY_BOOSTER_2_REPRINTS = 5911


def _product(mcm_id: str, name: str, expansion_id: int, number: str = "") -> dict:
    return {
        "mcmId": mcm_id,
        "mcmMetaId": f"meta-{mcm_id}",
        "expansionId": expansion_id,
        "setCode": "PLST" if expansion_id == THE_LIST else "MB2",
        "nameLower": name.lower(),
        "number": number,
        "mcmVariant": None,
    }


def _card(scryfall_id: str, name: str, number: str, cardmarket_id: int | None = None) -> dict:
    return {
        "id": scryfall_id,
        "set": "plst",
        "name": name,
        "collectorNumber": number,
        "cardmarketId": cardmarket_id,
    }


def _build_lookup(products: list[dict], cards: list[dict]) -> dict[str, str]:
    """Run _build_plst_mcm_lookup against fake data and return scryfallId -> mcmId."""
    cards_lf = pl.LazyFrame(
        cards,
        schema={
            "id": pl.String,
            "set": pl.String,
            "name": pl.String,
            "collectorNumber": pl.String,
            "cardmarketId": pl.Int64,
        },
    )
    ctx = PipelineContext.for_testing(cards_lf=cards_lf)
    ctx._mcm_price_lookup_enriched = pl.LazyFrame(products, schema_overrides={"mcmVariant": pl.String})
    ctx._build_plst_mcm_lookup()

    assert ctx.plst_mcm_lf is not None
    df = ctx.plst_mcm_lf.collect()
    return dict(zip(df["scryfallId"].to_list(), df["mcmId"].to_list(), strict=True))


class TestBuildPlstMcmLookup:
    def test_the_list_matches_number_after_source_set(self) -> None:
        mapping = _build_lookup(
            products=[_product("685626", "Urza's Saga", THE_LIST, "259")],
            cards=[_card("a", "Urza's Saga", "MH2-259")],
        )
        assert mapping == {"a": "685626"}

    def test_mystery_booster_reprint_matches_unique_name(self) -> None:
        mapping = _build_lookup(
            products=[_product("793106", "The Birth of Meletis", MYSTERY_BOOSTER_2_REPRINTS)],
            cards=[_card("a", "The Birth of Meletis", "THB-5")],
        )
        assert mapping == {"a": "793106"}

    def test_card_scryfall_already_links_is_skipped(self) -> None:
        mapping = _build_lookup(
            products=[_product("685626", "Urza's Saga", THE_LIST, "259")],
            cards=[_card("a", "Urza's Saga", "MH2-259", cardmarket_id=999)],
        )
        assert not mapping

    def test_product_another_card_uses_is_skipped(self) -> None:
        mapping = _build_lookup(
            products=[_product("793106", "The Birth of Meletis", MYSTERY_BOOSTER_2_REPRINTS)],
            cards=[
                _card("a", "The Birth of Meletis", "THB-5"),
                {**_card("b", "Other Card", "1", cardmarket_id=793106), "set": "mb2"},
            ],
        )
        assert not mapping

    def test_number_shared_by_source_sets_is_skipped(self) -> None:
        mapping = _build_lookup(
            products=[_product("800001", "Sol Ring", THE_LIST, "1")],
            cards=[_card("a", "Sol Ring", "C13-1"), _card("b", "Sol Ring", "C14-1")],
        )
        assert not mapping

    def test_name_shared_by_printings_is_skipped(self) -> None:
        mapping = _build_lookup(
            products=[_product("800002", "Lightning Bolt", MYSTERY_BOOSTER_2_REPRINTS)],
            cards=[_card("a", "Lightning Bolt", "M10-146"), _card("b", "Lightning Bolt", "2XM-129")],
        )
        assert not mapping

    def test_name_shared_by_products_is_skipped(self) -> None:
        mapping = _build_lookup(
            products=[
                _product("800003", "Opt", MYSTERY_BOOSTER_2_REPRINTS),
                _product("800004", "Opt", MYSTERY_BOOSTER_2_REPRINTS),
            ],
            cards=[_card("a", "Opt", "XLN-65")],
        )
        assert not mapping

    def test_other_expansions_are_not_matched_by_name(self) -> None:
        mapping = _build_lookup(
            products=[_product("800005", "The Birth of Meletis", 2556)],
            cards=[_card("a", "The Birth of Meletis", "THB-5")],
        )
        assert not mapping
