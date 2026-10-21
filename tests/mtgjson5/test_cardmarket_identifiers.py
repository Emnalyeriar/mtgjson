"""Regression tests for Cardmarket card identity mapping."""

from __future__ import annotations

import polars as pl

from mtgjson5.data.context import PipelineContext
from mtgjson5.pipeline.stages.identifiers import join_cardmarket_ids


def _mcm_lookup() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "mcmId": ["750355", "123456"],
            "mcmMetaId": ["7595", "654321"],
            "setCode": ["RVR", "TST"],
            "nameLower": ["hallowed fountain", "fallback card"],
            "number": ["404", "1"],
        }
    )


def test_scryfall_cardmarket_id_preserves_rvr_variant_identity():
    cards = pl.LazyFrame(
        {
            "name": ["Hallowed Fountain", "Hallowed Fountain"],
            "setCode": ["RVR", "RVR"],
            "number": ["404", "404z"],
            "cardmarketId": [748753, 750355],
        }
    )
    ctx = PipelineContext(_test_data={"_mcm_lookup_lf": _mcm_lookup()})

    result = join_cardmarket_ids(cards, ctx).collect()

    assert result["mcmId"].to_list() == ["748753", "750355"]
    assert result["mcmMetaId"].to_list() == ["7595", None]


def test_cardmarket_lookup_fills_missing_scryfall_id():
    cards = pl.LazyFrame(
        {
            "name": ["Fallback Card"],
            "setCode": ["TST"],
            "number": ["1"],
            "cardmarketId": [None],
        },
        schema={
            "name": pl.String,
            "setCode": pl.String,
            "number": pl.String,
            "cardmarketId": pl.Int64,
        },
    )
    ctx = PipelineContext(_test_data={"_mcm_lookup_lf": _mcm_lookup()})

    result = join_cardmarket_ids(cards, ctx).collect()

    assert result["mcmId"].to_list() == ["123456"]
    assert result["mcmMetaId"].to_list() == ["654321"]


def test_plst_lookup_fills_card_left_unlinked():
    cards = pl.LazyFrame(
        {
            "scryfallId": ["linked", "unlinked"],
            "name": ["Urza's Saga", "The Birth of Meletis"],
            "setCode": ["PLST", "PLST"],
            "number": ["MH2-259", "THB-5"],
            "cardmarketId": [685626, None],
        }
    )
    ctx = PipelineContext(_test_data={"_mcm_lookup_lf": _mcm_lookup()})
    ctx.plst_mcm_lf = pl.LazyFrame(
        {
            "scryfallId": ["linked", "unlinked"],
            "mcmId": ["111111", "793106"],
            "mcmMetaId": ["1", "2"],
        }
    )

    result = join_cardmarket_ids(cards, ctx).collect().sort("scryfallId")

    assert result["mcmId"].to_list() == ["685626", "793106"]
