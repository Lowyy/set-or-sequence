"""Loss functions: the pinball (quantile) loss and the squared error.

Pinball loss for one quantile level tau, forecast q and outcome y:
    rho_tau(y - q) = tau * (y - q)         if y >= q   (outcome above the forecast)
                   = (tau - 1) * (y - q)   if y <  q   (outcome below the forecast)
It is smallest on average when q is the true tau-quantile of y. Example with tau = 0.05:
being 1% too high costs 0.95 * 1%, being 1% too low costs only 0.05 * 1%, so the best q sits
low, where only 5% of outcomes fall below it.

The distribution forecast is scored against every day of next month. For one stock-month:
    loss = average over the 11 levels of ( average over the valid days of rho_tau(y_d - q_tau) )
and everything is divided ONCE by the loss divisor (the window's volatility, with its floor).
Dividing by the volatility is the same as computing the loss on standardised returns
y_d / sigma, so a volatile stock does not count more just because its returns are bigger.

Drafted with the help of Claude Code.
"""

import torch

from .models import QUANTILE_LEVELS


def equal_level_weights():
    """Every quantile level counts the same: 1/11 each. This is our main choice."""
    n = len(QUANTILE_LEVELS)
    return torch.full((n,), 1.0 / n)


def trapezoid_level_weights():
    """Weights that approximate an integral over the levels from 0.01 to 0.99.

    Each level gets half the distance to its neighbours, so the tails (where the levels are
    close together) get little weight. Only used as a secondary score.
    """
    taus = QUANTILE_LEVELS
    n = len(taus)
    weights = []
    for i in range(n):
        if i == 0:
            w = (taus[1] - taus[0]) / 2
        elif i == n - 1:
            w = (taus[n - 1] - taus[n - 2]) / 2
        else:
            w = (taus[i + 1] - taus[i - 1]) / 2
        weights.append(w)
    weights = torch.tensor(weights)
    return weights / weights.sum()


def pinball_loss_per_level(quantile_forecasts, outcomes, outcome_is_valid, loss_divisor):
    """Pinball loss of each stock-month at each quantile level.

    quantile_forecasts  (batch, 11)   forecasts in raw return units
    outcomes            (batch, days) next month's daily returns (any value where not valid)
    outcome_is_valid    (batch, days) True for a real trading day with a return
    loss_divisor        (batch,)      the number we divide by (volatility with floor)

    Returns a tensor (batch, 11): for each stock-month and level, the average loss over the
    valid days of the next month.
    """
    taus = torch.tensor(QUANTILE_LEVELS, device=quantile_forecasts.device)

    # Missing days are stored as NaN. NaN * 0 is still NaN, so we replace them by 0 first;
    # the mask below then removes them from the average.
    outcomes = torch.where(outcome_is_valid, outcomes, torch.zeros_like(outcomes))

    # error[b, d, k] = (outcome of day d - forecast of level k) / divisor, for stock-month b
    error = outcomes.unsqueeze(2) - quantile_forecasts.unsqueeze(1)    # (batch, days, 11)
    error = error / loss_divisor.view(-1, 1, 1)

    loss_if_above = taus * error             # used when the outcome is above the forecast
    loss_if_below = (taus - 1.0) * error     # used when the outcome is below the forecast
    loss = torch.maximum(loss_if_above, loss_if_below)   # picks the right one (both cases >= 0)

    valid = outcome_is_valid.unsqueeze(2).float()        # (batch, days, 1)
    total_over_days = (loss * valid).sum(dim=1)          # (batch, 11)
    number_of_days = valid.sum(dim=1).clamp(min=1)       # (batch, 1)
    return total_over_days / number_of_days


def pinball_loss(quantile_forecasts, outcomes, outcome_is_valid, loss_divisor,
                 level_weights=None):
    """One number per stock-month: the weighted average of the 11 per-level losses."""
    if level_weights is None:
        level_weights = equal_level_weights()
    per_level = pinball_loss_per_level(quantile_forecasts, outcomes, outcome_is_valid,
                                       loss_divisor)
    level_weights = level_weights.to(per_level.device)
    return (per_level * level_weights).sum(dim=1)


def squared_error(mean_forecasts, outcomes):
    """Squared error of the mean forecast, in raw return units. One number per stock-month."""
    return (outcomes - mean_forecasts) ** 2
