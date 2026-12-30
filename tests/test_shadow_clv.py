"""CLV for hybrid shadow picks: every DIAMOND / STRONG prop (staked or not) is closed at
``lineup_close`` from the same pre-tipoff snapshot as the main ledger."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_quant.pipeline import hybrid_ledger as hl
from nba_quant.pipeline import ledger as lg
from nba_quant.pipeline import wave_scheduler as ws
from nba_quant.pricing.ontario_pricer import OFFER_COLS, no_vig_from_american

ET = "America/New_York"


def et(h, m=0, day=27):
    return pd.Timestamp(2026, 11, day, h, m, tz=ET).tz_convert("UTC")


def games():
    return pd.DataFrame([
        {"event_id": "g1", "tip_utc": et(19, 0), "home": "DET", "away": "MIL"},
        {"event_id": "g2", "tip_utc": et(19, 30), "home": "MIN", "away": "MEM"},
        {"event_id": "g3", "tip_utc": et(19, 30), "home": "BOS", "away": "NYK"},
    ])


def shadow_row(**kw):
    row = {c: None for c in hl.SHADOW_COLS}
    row.update({"entry_id": "s1", "slate_date": "2026-11-27", "wave_id": "tip_1930", "placed_at": et(17).isoformat(),
                "event_id": "g3", "game_label": "NYK @ BOS", "market": "player_rebounds", "player": "Jaylen Brown",
                "team": "BOS", "selection": "over", "line": 6.5, "book": "fanduel", "entry_american": -110,
                "entry_decimal": 1.9091, "entry_novig_p": 0.5, "main_stake": 0.0, "hybrid_score": 84.0,
                "hybrid_tier": hl.DIAMOND, "odds_source": "live", "status": "open", "guarded": False})
    row.update(kw)
    return row


def prop_offers(event_id, market, player, line, over=-130, under=110, books=("pinnacle", "fanduel")):
    return pd.DataFrame([{"event_id": event_id, "market": market, "player": player, "line": line, "selection": s,
                          "book": b, "american": a} for b in books for s, a in (("over", over), ("under", under))],
                        columns=OFFER_COLS)


def novig(a, b):
    return float(no_vig_from_american([a, b])[0])


def test_close_shadow_fills_clv_and_keeps_the_status_open():
    sh = pd.DataFrame([shadow_row(), shadow_row(entry_id="s2", event_id="g1", player="Cade Cunningham")])
    offers = prop_offers("g3", "player_rebounds", "Jaylen Brown", 6.5)
    out, n_ok, n_miss = hl.close_shadow(sh, offers, event_ids={"g3"}, now=et(19, 15).to_pydatetime(),
                                        tips={"g3": et(19, 30)})
    assert (n_ok, n_miss) == (1, 0)
    r = out.set_index("entry_id").loc["s1"]
    assert r["status"] == "open" and r["close_kind"] == lg.CLOSE_TIPOFF and r["close_mins_to_tip"] == 15.0
    assert r["clv_prob"] == pytest.approx(novig(-130, 110) - 0.5)
    assert r["clv_pct"] == pytest.approx(1.9091 * novig(-130, 110) - 1)
    assert pd.isna(out.set_index("entry_id").loc["s2", "clv_prob"])          # other event untouched


def test_close_shadow_skips_graded_mock_priced_and_keeps_an_earlier_close():
    sh = pd.DataFrame([shadow_row(entry_id="g", status="graded"), shadow_row(entry_id="m", odds_source="mock"),
                       shadow_row(entry_id="k", close_novig_p=0.55, clv_prob=0.05, close_kind="tipoff")])
    empty = pd.DataFrame(columns=OFFER_COLS)
    out, n_ok, n_miss = hl.close_shadow(sh, empty, event_ids={"g3"}, now=et(19, 15).to_pydatetime())
    assert (n_ok, n_miss) == (0, 1)
    k = out.set_index("entry_id").loc["k"]
    assert k["clv_prob"] == pytest.approx(0.05) and k["close_novig_p"] == pytest.approx(0.55)
    # a provisional pull never overrides a tipoff close
    assert hl.open_markets(sh, {"g3"}, kind=lg.CLOSE_PROVISIONAL) == {}
    assert hl.open_markets(sh, {"g3"}) == {"g3": {"player_rebounds"}}


def test_shadow_summary_reports_clv():
    sh = pd.DataFrame([shadow_row(clv_prob=0.02), shadow_row(entry_id="s2", clv_prob=-0.01),
                       shadow_row(entry_id="s3")])
    s = hl.shadow_summary(sh)["byTier"][hl.DIAMOND]
    assert s["clvN"] == 2 and s["clvMean"] == pytest.approx(0.005) and s["beatClose"] == pytest.approx(0.5)
    assert hl.shadow_summary(hl.empty_shadow())["allTime"]["clvN"] == 0


def _run(tmp_path, monkeypatch, *, main_rows, shadow_rows, hybrid=True, shadow_clv=True):
    path = tmp_path / "ledger" / "predictions_ledger.jsonl"
    lg.save_ledger(pd.DataFrame(main_rows, columns=lg.ENTRY_COLS) if main_rows else lg.empty_ledger(), path)
    hl.save_shadow(pd.DataFrame(shadow_rows).reindex(columns=hl.SHADOW_COLS), path.parent / hl.HYBRID_LEDGER_NAME)
    calls = {}

    def fake_snapshot(ctx, g, wave_id, run_type, prop_ids):
        calls["prop_ids"] = {k: list(v) for k, v in prop_ids.items()}
        return {"credits": [{"last": 6}, {"last": 4}]}

    offers = pd.concat([prop_offers("g3", "player_rebounds", "Jaylen Brown", 6.5),
                        prop_offers("g2", "player_points", "Ja Morant", 22.5, over=-120, under=100)],
                       ignore_index=True)
    monkeypatch.setattr(ws, "_odds_snapshot", fake_snapshot)
    monkeypatch.setattr(ws.oa, "parse_snapshot", lambda snap, g, player_names=None: (offers, {"credits_remaining": 900}))
    monkeypatch.setattr(ws, "_rerender_clv", lambda ctx, led: None)
    g, _ = ws.group_waves(games())
    tip = ws.group_tips(g).set_index("wave_id").loc["tip_1930"].to_dict() | {"wave_id": "tip_1930"}
    ctx = ws.RunContext(day=pd.Timestamp("2026-11-27"), now=et(19, 15).to_pydatetime(), ledger_path=path,
                        state_path=tmp_path / "state" / "dispatched_runs.json", risk_shadow=False,
                        hybrid=hybrid, shadow_clv=shadow_clv)
    res = ws.run_tipoff_close(ctx, g, tip)
    return res, calls, hl.load_shadow(path.parent / hl.HYBRID_LEDGER_NAME).set_index("entry_id")


def main_prop(**kw):
    row = {c: None for c in lg.ENTRY_COLS}
    row.update({"entry_id": "m1", "slate_date": "2026-11-27", "wave_id": "tip_1930", "placed_at": et(18).isoformat(),
                "event_id": "g2", "game_label": "MEM @ MIN", "market": "player_points", "market_type": "prop",
                "player": "Ja Morant", "team": "MEM", "selection": "over", "line": 22.5, "book": "fanduel",
                "entry_american": -110, "entry_decimal": 1.9091, "entry_novig_p": 0.5, "stake": 10.0,
                "status": "open", "odds_source": "live"})
    row.update(kw)
    return row


def test_close_run_adds_shadow_only_events_and_markets_to_the_pull(tmp_path, monkeypatch):
    res, calls, out = _run(tmp_path, monkeypatch, main_rows=[main_prop()], shadow_rows=[shadow_row()])
    assert calls["prop_ids"] == {"g2": ["player_points"], "g3": ["player_rebounds"]}
    assert res["closed"] == 1 and res["shadow_close"]["closed"] == 1
    assert out.loc["s1", "clv_prob"] == pytest.approx(novig(-130, 110) - 0.5)


def test_shadow_only_cluster_still_pulls_and_closes(tmp_path, monkeypatch):
    res, calls, out = _run(tmp_path, monkeypatch, main_rows=[], shadow_rows=[shadow_row()])
    assert calls["prop_ids"] == {"g3": ["player_rebounds"]}
    assert res["closed"] == 0 and res["shadow_close"]["closed"] == 1


@pytest.mark.parametrize("hybrid,shadow_clv", [(False, True), (True, False)])
def test_shadow_close_is_off_without_hybrid_or_when_switched_off(tmp_path, monkeypatch, hybrid, shadow_clv):
    res, calls, out = _run(tmp_path, monkeypatch, main_rows=[main_prop()], shadow_rows=[shadow_row()],
                           hybrid=hybrid, shadow_clv=shadow_clv)
    assert calls["prop_ids"] == {"g2": ["player_points"]} and "shadow_close" not in res
    assert pd.isna(out.loc["s1", "clv_prob"])
