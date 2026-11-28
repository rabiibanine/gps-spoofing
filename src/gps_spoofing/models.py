"""The LSTM detector."""

from torch import nn


class LSTMDetector(nn.Module):
    """Reads a run one step at a time and outputs, at every step, a 'logit':
    a number that is high when the step looks like an attack.
    sigmoid(logit) is the probability of attack."""

    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)  # the memory
        self.head = nn.Linear(hidden, 1)  # memory -> one number

    def forward(self, x):  # x: (batch, time, features)
        memory_out, _ = self.lstm(x)  # (batch, time, hidden)
        return self.head(memory_out).squeeze(-1)  # (batch, time)
