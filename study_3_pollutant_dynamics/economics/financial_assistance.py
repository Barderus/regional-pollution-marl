"""Voluntary discrete currency transfers for Study 3 v2."""

import math


DEFAULT_TRANSFER_FRACTIONS = (0.05, 0.20)
RECIPIENT_FRACTION = 0.90
TRANSACTION_COST_FRACTION = 0.10


def resolve_transfers(balances, active, requests, transfer_fractions=DEFAULT_TRANSFER_FRACTIONS):
    """Resolve simultaneous transfer requests from start-of-year balances.

    A request is ``None`` or ``(recipient_index, tier_index)``. Credits are
    applied after every donor debit, so same-year incoming aid cannot finance
    an outgoing transfer. Invalid requests are rejected without changing cash.
    """
    if len(balances) != len(active) or len(active) != len(requests):
        raise ValueError("balances, active flags, and requests must have equal lengths")
    fractions = tuple(float(value) for value in transfer_fractions)
    if not fractions or any(not math.isfinite(value) or not 0 < value <= 1 for value in fractions):
        raise ValueError("Transfer fractions must be finite and in (0, 1]")
    cash = [float(value) for value in balances]
    if any(not math.isfinite(value) or value < 0 for value in cash):
        raise ValueError("Balances must be finite and nonnegative")
    if any(type(value) is not bool for value in active):
        raise TypeError("Active flags must be Boolean")

    debits = [0.0] * len(cash)
    # Resolve every request from starting balances before applying any transfer.
    credits = [0.0] * len(cash)
    ledger = []
    for donor, request in enumerate(requests):
        if request is None:
            continue
        if not active[donor]:
            ledger.append({"donor": donor, "accepted": False, "reason": "inactive_donor"})
            continue
        if not isinstance(request, (tuple, list)) or len(request) != 2:
            raise ValueError("Transfer request must be a recipient/tier pair")
        recipient, tier = request
        if type(recipient) is not int or not 0 <= recipient < len(cash) or recipient == donor:
            ledger.append({"donor": donor, "accepted": False, "reason": "invalid_recipient"})
            continue
        if not active[recipient]:
            ledger.append({"donor": donor, "recipient": recipient, "accepted": False,
                           "reason": "inactive_recipient"})
            continue
        if type(tier) is not int or not 0 <= tier < len(fractions):
            ledger.append({"donor": donor, "recipient": recipient, "accepted": False,
                           "reason": "invalid_tier"})
            continue
        amount = cash[donor] * fractions[tier]
        if amount <= 0 or amount > cash[donor]:
            ledger.append({"donor": donor, "recipient": recipient, "accepted": False,
                           "reason": "insufficient_funds"})
            continue
        debits[donor] += amount
        credits[recipient] += amount * RECIPIENT_FRACTION
        ledger.append({"donor": donor, "recipient": recipient, "tier": tier, "amount": amount,
                       "recipient_credit": amount * RECIPIENT_FRACTION,
                       "transaction_cost": amount * TRANSACTION_COST_FRACTION, "accepted": True})

    next_balances = [cash[index] - debits[index] + credits[index] for index in range(len(cash))]
    total_transaction_cost = sum(row.get("transaction_cost", 0.0) for row in ledger)
    residual = sum(cash) - sum(next_balances) - total_transaction_cost
    if any(value < -1e-9 for value in next_balances) or abs(residual) > 1e-8 * max(1.0, sum(cash)):
        raise ArithmeticError("Transfer ledger violates affordability or currency conservation")
    next_balances = [max(0.0, value) for value in next_balances]
    return {"balances": tuple(next_balances), "ledger": tuple(ledger),
            "transaction_cost_total": total_transaction_cost, "mass_balance_residual": residual}

