import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCritic(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=128, use_lstm=False):
        super().__init__()

        self.use_lstm = use_lstm

        self.fc1 = nn.Linear(input_dim, hidden_dim)

        if use_lstm:
            self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        self.actor = nn.Linear(hidden_dim, 4)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x, hidden=None):
        """
        x shape:
        - Without LSTM: (batch, input_dim)
        - With LSTM: (batch, seq_len, input_dim)
        """

        if not self.use_lstm:
            # Remove sequence dimension if present
            if x.dim() == 3:
                x = x.squeeze(1)

            x = F.relu(self.fc1(x))

            logits = self.actor(x)
            value = self.critic(x)

            return logits, value, None

        else:
            # LSTM case
            x = F.relu(self.fc1(x))
            x, hidden = self.lstm(x, hidden)

            # Take last time step
            #x = x[:, -1, :]

            logits = self.actor(x)
            value = self.critic(x)

            return logits, value, hidden