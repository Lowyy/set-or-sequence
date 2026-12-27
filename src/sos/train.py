"""Training one network and making its forecasts.

The training loop, step by step, for every mini-batch of 1,024 stock-months:
    1. shuffle the days of each window for the version (A: no shuffle, B, D)
    2. forward pass: the network forecasts (in scaled units)
    3. multiply by the scale to get back to returns, compute the loss
       (quantiles: the window's volatility; mean: one common number, see features.py)
    4. backward pass, then clip the gradient norm at 1.0 (we record the norm before clipping)
    5. AdamW step

After each pass over the training data (an epoch) we compute the loss on the validation
months. The validation windows of B and D are shuffled once with a fixed seed, so every epoch
and every candidate setting is judged on exactly the same shuffled windows. We keep the weights
of the best epoch and stop when the validation loss has not improved for `patience` epochs in
a row. Any improvement counts: the differences between
models that we want to measure are only a few tenths of a percent, so a threshold such as
"at least 0.1% better" stopped training too early in the simulation check.

For fairness between A, B and D, all three use the same starting weights (same seed), the
same training rows and the same order of mini-batches. Only the shuffling of days differs,
and it uses its own random generator, so it does not change the batch order.

Drafted with the help of Claude Code.
"""

import copy
import time

import numpy as np
import pandas as pd
import torch

from .features import take
from .losses import pinball_loss, squared_error
from .perms import shuffle_windows


def make_optimizer(model, learning_rate, weight_decay=1e-4):
    """AdamW with weight decay on the weight matrices only (not on the biases)."""
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        if parameter.ndim > 1:
            weights.append(parameter)
        else:
            biases.append(parameter)
    groups = [{"params": weights, "weight_decay": weight_decay},
              {"params": biases, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)


def forecasts_in_returns(network_output, batch, target):
    """The network works in scaled units; multiply by the scale to get returns.

    Quantiles are multiplied by the window's own volatility (a volatile stock has wider
    quantiles). The mean forecast is multiplied by one common number, the standard deviation
    of the training target, so that its size is learned by the network and not imposed.
    """
    if target == "dist":
        return network_output * batch["out_scale"].unsqueeze(1)
    return network_output * batch["mean_scale"]


def loss_per_stock_month(network_output, batch, target):
    forecast = forecasts_in_returns(network_output, batch, target)
    if target == "dist":
        return pinball_loss(forecast, batch["next_days"], batch["next_valid"],
                            batch["loss_divisor"])
    return squared_error(forecast, batch["relative_return"])


def average_by_month(values, months):
    """Average within each month first, then over months: every month counts the same."""
    per_month = pd.Series(np.asarray(values)).groupby(np.asarray(months)).mean()
    return float(per_month.mean())


VALIDATION_SHUFFLE_SEED = 12345


def validation_loss(model, data, version, target, seed=VALIDATION_SHUFFLE_SEED,
                    batch_size=8192):
    """Loss on validation data with one fixed shuffle per window, averaged month by month."""
    generator = np.random.default_rng(seed)
    model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, len(data["rows"]), batch_size):
            index = torch.arange(start, min(start + batch_size, len(data["rows"])))
            batch = take(data, index)
            windows = shuffle_windows(batch["windows"], version, generator)
            output = model(windows, batch["statics"])
            losses.append(loss_per_stock_month(output, batch, target))
    losses = torch.cat(losses).numpy()
    return average_by_month(losses, data["month"])


def train_model(model, train, val, version, target, learning_rate,
                max_epochs=20, patience=3, fixed_epochs=None, batch_size=1024,
                seed=0, min_improvement=0.0, weight_decay=1e-4, log=print):
    """Train `model` in place. Returns (history, best_epoch).

    fixed_epochs  if given, train exactly that many epochs and do not use validation
                  (this is how the walk-forward refits are trained).
    weight_decay  AdamW weight decay; 1e-4 for the networks (very light), larger values are
                  used as the penalty of the linear benchmark.
    min_improvement  share by which the validation loss must fall to count as better.
                  0 in every run (any improvement counts, see the top of this file).
    """
    optimizer = make_optimizer(model, learning_rate, weight_decay)
    batch_order_generator = torch.Generator().manual_seed(seed)
    shuffle_generator = np.random.default_rng(seed + 1)

    n = len(train["rows"])
    number_of_epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    use_validation = fixed_epochs is None and val is not None

    history = []
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    epochs_without_improvement = 0

    for epoch in range(1, number_of_epochs + 1):
        started = time.time()
        model.train()
        order = torch.randperm(n, generator=batch_order_generator)
        batch_losses, gradient_norms = [], []

        for start in range(0, n, batch_size):
            index = order[start:start + batch_size]
            batch = take(train, index)
            windows = shuffle_windows(batch["windows"], version, shuffle_generator)

            output = model(windows, batch["statics"])
            loss = loss_per_stock_month(output, batch, target).mean()

            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0,
                                                  error_if_nonfinite=True)
            optimizer.step()

            batch_losses.append(loss.item())
            gradient_norms.append(norm.item())

        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "grad_norm_median": float(np.median(gradient_norms)),
            "share_clipped": float(np.mean(np.array(gradient_norms) > 1.0)),
            "seconds": round(time.time() - started, 1),
        }

        if use_validation:
            record["val_loss"] = validation_loss(model, val, version, target)
            if record["val_loss"] < best_loss * (1 - min_improvement):
                best_loss, best_epoch = record["val_loss"], epoch
                best_weights = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        history.append(record)
        log(", ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
                      for k, v in record.items()))

        if use_validation and epochs_without_improvement >= patience:
            break

    if use_validation and best_weights is not None:
        model.load_state_dict(best_weights)
    else:
        best_epoch = number_of_epochs
    return history, best_epoch


def predict(model, data, version, target, number_of_shuffles=16, seed=2024,
            batch_size=8192):
    """Forecasts in return units, as a numpy array: (n, 11) for 'dist', (n,) for 'mean'.

    Version A is predicted once. For B and D we average the forecasts over
    `number_of_shuffles` random shuffles, so the result does not depend on one lucky shuffle.
    """
    if version == "A":
        number_of_shuffles = 1
    generator = np.random.default_rng(seed)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(data["rows"]), batch_size):
            index = torch.arange(start, min(start + batch_size, len(data["rows"])))
            batch = take(data, index)
            total = None
            for _ in range(number_of_shuffles):
                windows = shuffle_windows(batch["windows"], version, generator)
                output = model(windows, batch["statics"])
                total = output if total is None else total + output
            average = total / number_of_shuffles
            outputs.append(forecasts_in_returns(average, batch, target))
    return torch.cat(outputs).numpy()


def score(forecasts, data, target, divide_by_volatility=True):
    """Loss of given forecasts (numpy, return units) for each stock-month.

    divide_by_volatility  for the distribution only. True: the main score (pinball loss divided
                          once by the 63-day volatility). False: the raw pinball loss in return
                          units, reported as a check (volatile stocks then count more).
    """
    forecasts = torch.as_tensor(forecasts, dtype=torch.float32)
    if target == "dist":
        divisor = data["loss_divisor"]
        if not divide_by_volatility:
            divisor = torch.ones_like(divisor)
        return pinball_loss(forecasts, data["next_days"], data["next_valid"], divisor).numpy()
    return squared_error(forecasts, data["relative_return"]).numpy()
