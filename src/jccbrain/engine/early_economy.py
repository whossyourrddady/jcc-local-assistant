"""Price stage two decisions in gold before comparing the round's actions."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from jccbrain.core.rules import SetRules


@dataclass(frozen=True)
class StreakPrice:
    hold_value: float
    spend_value: float
    max_spend: int


def next_streak(streak: int, win: bool) -> int:
    return max(streak, 0) + 1 if win else min(streak, 0) - 1


def alternating(results: tuple[bool, ...]) -> bool:
    return results[-3:] in ((True, False, True), (False, True, False))


def price_stage2(rules: SetRules, round_number: int, gold: int, streak: int, spend: int,
                 hold_win: tuple[float, float], spend_win: tuple[float, float],
                 loss_damage: float = 0.) -> StreakPrice:
    """Use supplied current/future win scenarios with interest and streak compounding."""
    income = rules.early_income
    assert income is not None

    @lru_cache(maxsize=None)
    def value(round_: int, cash: int, chain: int, win_odds: tuple[float, float]) -> float:
        kind = rules.round_kind(f'2-{round_}')
        if round_ == 7:
            bonus = rules.streak_bonus(abs(chain)) if income.pve_streak_bonus else 0
            return cash + income.base_gold + rules.interest(cash) + bonus
        if kind == 'carousel':
            return value(round_ + 1, cash, chain, win_odds)
        p = win_odds[round_ != round_number]
        win_chain = next_streak(chain, True)
        lose_chain = next_streak(chain, False)
        won = cash + income.win_gold
        win_cash = won + income.base_gold + rules.interest(won) + rules.streak_bonus(win_chain)
        lose_cash = cash + income.base_gold + rules.interest(cash) + rules.streak_bonus(-lose_chain)
        lose_cost = loss_damage * income.hp_gold_weight
        return (p * value(round_ + 1, win_cash, win_chain, win_odds)
                + (1-p) * (value(round_ + 1, lose_cash, lose_chain, win_odds) - lose_cost))

    hold_value = value(round_number, gold, streak, hold_win)
    spend_value = value(round_number, gold - spend, streak, spend_win)
    max_spend = next((cost for cost in range(gold, 0, -1)
                      if value(round_number, gold - cost, streak, spend_win) >= hold_value), 0)
    return StreakPrice(hold_value, spend_value, max_spend)
