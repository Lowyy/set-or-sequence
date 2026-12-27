"""The two neural networks: an LSTM and a DeepSets model.

Both networks look at one window of daily returns and produce a forecast:
    - for the distribution target: 11 quantiles of next month's daily returns
    - for the mean target: one number, next month's return relative to the other stocks

Both networks end with the same small "head":
    summary of the window + static inputs  ->  32 neurons with ReLU  ->  output

The difference is how they summarise the window:
    LSTM      reads the days one after the other and keeps a memory (the hidden state).
              The order of the days can matter.
    DeepSets  transforms every day on its own with a small network (called phi), then takes
              the average and the maximum over the days. An average and a maximum do not
              change when the days are shuffled, so the order cannot matter.

A third, much smaller model is only a diagnostic: the static MLP. It is the same head with no
window summary at all, so it sees only the static inputs (size, volatility, zero-return share,
missing days and the window's 11 quantiles). If the LSTM and DeepSets do not beat it, the
day-by-day window adds nothing beyond these order-free summaries.

Drafted with the help of Claude Code.
"""

import torch
from torch import nn
from torch.nn import functional as F

# The 11 quantile levels we forecast
QUANTILE_LEVELS = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99]
NUMBER_OF_QUANTILES = len(QUANTILE_LEVELS)
MEDIAN_POSITION = QUANTILE_LEVELS.index(0.50)   # = 5, the middle of the list

HEAD_NEURONS = 32


def count_parameters(model):
    """Number of numbers the optimiser can change in this model."""
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total += parameter.numel()
    return total


def inverse_softplus(y):
    """The x such that softplus(x) = y (for y > 0).

    softplus(x) = log(1 + exp(x)), so x = log(exp(y) - 1).
    We write it as y + log(1 - exp(-y)), which gives the same number but does not overflow
    when y is large.
    """
    return y + torch.log(-torch.expm1(-y))


def raw_output_to_quantiles(raw):
    """Turn the 11 raw outputs of the network into 11 quantiles that never cross.

    raw has shape (batch, 11). We read it as:
        raw[:, 5]      the median
        raw[:, 0:5]    five numbers for the gaps below the median
        raw[:, 6:11]   five numbers for the gaps above the median
    softplus makes every gap positive. Then we start at the median and add the gaps going
    outwards, so each quantile is always above the one before it.

    Example: median = 0, upper gaps = 1, 2, 3, 4, 5
             upper quantiles = 1, 3, 6, 10, 15 (running sum)
    """
    median = raw[:, MEDIAN_POSITION:MEDIAN_POSITION + 1]          # shape (batch, 1)

    gaps_below = F.softplus(raw[:, :MEDIAN_POSITION])             # shape (batch, 5)
    gaps_above = F.softplus(raw[:, MEDIAN_POSITION + 1:])         # shape (batch, 5)

    # Upper quantiles: median + running sum of the gaps above.
    upper_quantiles = median + torch.cumsum(gaps_above, dim=1)

    # Lower quantiles: gap number 4 is the one right below the median, gap number 0 is
    # the one at the very bottom. So we flip the gaps, take the running sum from the median
    # downwards, and flip back to get the quantiles from lowest to highest.
    gaps_below_from_median = torch.flip(gaps_below, dims=[1])
    distance_below_median = torch.cumsum(gaps_below_from_median, dim=1)
    lower_quantiles = median - torch.flip(distance_below_median, dims=[1])

    return torch.cat([lower_quantiles, median, upper_quantiles], dim=1)


class Head(nn.Module):
    """The common last part of both networks."""

    def __init__(self, number_of_inputs, target):
        super().__init__()
        self.target = target
        if target == "dist":
            number_of_outputs = NUMBER_OF_QUANTILES
        else:
            number_of_outputs = 1

        self.hidden_layer = nn.Linear(number_of_inputs, HEAD_NEURONS)
        self.output_layer = nn.Linear(HEAD_NEURONS, number_of_outputs)

        # He (Kaiming) initialisation is the usual choice before a ReLU.
        nn.init.kaiming_normal_(self.hidden_layer.weight, nonlinearity="relu")
        nn.init.zeros_(self.hidden_layer.bias)

        # Small output weights: at the start, the forecast is mostly the output bias,
        # which we set to the unconditional training distribution (see start_from_data).
        with torch.no_grad():
            self.output_layer.weight.mul_(0.1)
            self.output_layer.bias.zero_()

    def start_from_data(self, training_quantiles=None, training_mean=0.0):
        """Set the output bias so that the untrained model already forecasts the average
        distribution of the training data (in scaled units).

        Without this, all ten gaps would start at softplus(0) = 0.69, which is far too wide.
        """
        with torch.no_grad():
            if self.target == "mean":
                self.output_layer.bias.fill_(training_mean)
                return

            q = torch.as_tensor(training_quantiles, dtype=torch.float32)   # 11 numbers
            gaps = q[1:] - q[:-1]                                          # 10 gaps
            gaps = torch.clamp(gaps, min=1e-3)     # a gap of exactly 0 has no inverse

            bias = torch.zeros(NUMBER_OF_QUANTILES)
            bias[MEDIAN_POSITION] = q[MEDIAN_POSITION]
            bias[:MEDIAN_POSITION] = inverse_softplus(gaps[:MEDIAN_POSITION])
            bias[MEDIAN_POSITION + 1:] = inverse_softplus(gaps[MEDIAN_POSITION:])
            self.output_layer.bias.copy_(bias)

    def forward(self, window_summary, static_inputs):
        both = torch.cat([window_summary, static_inputs], dim=1)
        hidden = F.relu(self.hidden_layer(both))
        raw = self.output_layer(hidden)
        if self.target == "dist":
            return raw_output_to_quantiles(raw)
        return raw[:, 0]   # the mean forecast is a single number per stock-month


class LSTMNet(nn.Module):
    """A one-layer LSTM. It reads the days in the order it is given, and we keep the hidden
    state after the last day as the summary of the window."""

    family = "lstm"

    def __init__(self, features_per_day, hidden_size, number_of_static_inputs, target):
        super().__init__()
        self.lstm = nn.LSTM(input_size=features_per_day, hidden_size=hidden_size,
                            batch_first=True)
        self.head = Head(hidden_size + number_of_static_inputs, target)
        self._initialise_lstm(hidden_size)

    def _initialise_lstm(self, H):
        """Standard choices for an LSTM:
        - input weights: Xavier initialisation
        - recurrent weights: orthogonal, which keeps the memory stable at the start
        - forget-gate bias = +1, so at the start the LSTM tends to remember rather than forget.

        PyTorch stacks the four gates in one matrix in the order: input, forget, cell, output.
        So rows 0..H-1 are the input gate, rows H..2H-1 the forget gate, and so on.
        PyTorch also has two bias vectors that are added together; we put the +1 in only one.
        """
        with torch.no_grad():
            for gate in range(4):
                rows = slice(gate * H, (gate + 1) * H)
                nn.init.xavier_uniform_(self.lstm.weight_ih_l0[rows])
                nn.init.orthogonal_(self.lstm.weight_hh_l0[rows])
            self.lstm.bias_ih_l0.zero_()
            self.lstm.bias_hh_l0.zero_()
            forget_gate_rows = slice(H, 2 * H)
            self.lstm.bias_ih_l0[forget_gate_rows] = 1.0

    def forward(self, windows, static_inputs):
        # windows: (batch, days, features). The LSTM returns the hidden state of every day
        # plus the final hidden state h_last of shape (1, batch, hidden_size).
        all_hidden_states, (h_last, c_last) = self.lstm(windows)
        summary = h_last[0]          # (batch, hidden_size)
        return self.head(summary, static_inputs)


class DeepSetsNet(nn.Module):
    """DeepSets: the same small network phi is applied to every day, then we pool.

    Each day is (stock return, market return, valid flag). Only valid days are pooled:
    missing days are ignored, they are not treated as a return of zero.
    """

    family = "deepsets"

    def __init__(self, width, number_of_static_inputs, target):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(2, width),       # input: stock return and market return of one day
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
        )
        for layer in self.phi:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        # the head gets the mean and the max of phi, so 2 * width numbers, plus the statics
        self.head = Head(2 * width + number_of_static_inputs, target)

    def forward(self, windows, static_inputs):
        returns_of_each_day = windows[:, :, 0:2]        # (batch, days, 2)
        valid = windows[:, :, 2:3] > 0.5                # (batch, days, 1), True if not missing

        day_features = self.phi(returns_of_each_day)    # (batch, days, width)

        # Mean over valid days only
        number_of_valid_days = valid.sum(dim=1).clamp(min=1)
        mean_features = (day_features * valid).sum(dim=1) / number_of_valid_days

        # Max over valid days only: missing days get -infinity so they never win the max
        day_features_for_max = day_features.masked_fill(~valid, float("-inf"))
        max_features = day_features_for_max.max(dim=1).values
        # (a window with no valid day at all would give -inf; we replace it by 0 to be safe)
        max_features = torch.where(torch.isinf(max_features),
                                   torch.zeros_like(max_features), max_features)

        summary = torch.cat([mean_features, max_features], dim=1)
        return self.head(summary, static_inputs)


class StaticNet(nn.Module):
    """The diagnostic static MLP: the common head, fed with the static inputs only.
    It receives the windows like the other networks (so the training code is the same) but
    never looks at them."""

    family = "static"

    def __init__(self, number_of_static_inputs, target):
        super().__init__()
        self.head = Head(number_of_static_inputs, target)

    def forward(self, windows, static_inputs):
        no_window_summary = static_inputs[:, :0]        # an empty (batch, 0) tensor
        return self.head(no_window_summary, static_inputs)


def deepsets_width_matching(number_of_parameters_to_match, number_of_static_inputs, target):
    """Find the DeepSets width whose parameter count is closest to a given number.

    We want the LSTM and DeepSets to have about the same number of parameters, so that
    neither one wins just because it is bigger. We simply try every width and keep the best.
    """
    best_width = None
    best_difference = None
    for width in range(4, 300):
        model = DeepSetsNet(width, number_of_static_inputs, target)
        difference = abs(count_parameters(model) - number_of_parameters_to_match)
        if best_difference is None or difference < best_difference:
            best_width = width
            best_difference = difference
    return best_width


def make_model(family, size, number_of_static_inputs, target, seed=0, features_per_day=3):
    """Build a network.

    family   'lstm', 'deepsets' or 'static'
    size     the LSTM hidden size (32 or 64). For DeepSets, the width is chosen so that it has
             about as many parameters as the LSTM of that size. Ignored for 'static'.
    seed     fixes the starting weights. Versions A, B and D use the same seed, so they
             start from exactly the same weights and only the order of the days differs.
    """
    if family == "lstm":
        torch.manual_seed(seed)
        return LSTMNet(features_per_day, size, number_of_static_inputs, target)

    if family == "deepsets":
        lstm_of_same_size = LSTMNet(features_per_day, size, number_of_static_inputs, target)
        target_count = count_parameters(lstm_of_same_size)
        width = deepsets_width_matching(target_count, number_of_static_inputs, target)
        torch.manual_seed(seed)
        return DeepSetsNet(width, number_of_static_inputs, target)

    if family == "static":
        torch.manual_seed(seed)
        return StaticNet(number_of_static_inputs, target)

    raise ValueError(f"Unknown family {family!r}, expected 'lstm', 'deepsets' or 'static'")
