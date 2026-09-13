import torch
import torch.nn as nn
from typing import Tuple

class ClinicalLSTM(nn.Module):
    """Bidirectional LSTM with temporal attention for clinical sequence classification."""

    def __init__(
        self,
        input_size: int = 6,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        n_classes: int = 1
    ) -> None:
        """Initializes the ClinicalLSTM model.

        Args:
            input_size: Number of features per timestep.
            hidden_size: Hidden dimension of LSTM layers.
            num_layers: Number of LSTM layers stacked.
            dropout: Dropout rate between LSTM layers (only if num_layers > 1) and in classification head.
            bidirectional: If True, uses a bidirectional LSTM.
            n_classes: Number of classification targets.
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm_hidden_dim = hidden_size * 2 if bidirectional else hidden_size
        
        # LSTM layer: Apply dropout only if stacking multiple layers
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional
        )
        
        # Attention layer (computes attention score per timestep)
        self.attention_linear = nn.Linear(self.lstm_hidden_dim, 1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.lstm_hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the sequence model.

        Args:
            x: Input sequence tensor of shape (batch_size, seq_len, input_size).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - logits of shape (batch_size, n_classes)
                - attention_weights of shape (batch_size, seq_len)
        """
        batch_size, seq_len, _ = x.shape
        
        # Determine sequence lengths dynamically from padded inputs.
        # A timestep is padded if all features are exactly zero.
        lengths = (x != 0.0).any(dim=2).sum(dim=1).cpu().clamp(min=1)
        
        # Pack the padded sequence for efficient LSTM computation
        packed_x = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        
        # Forward pass through LSTM
        packed_out, _ = self.lstm(packed_x)
        
        # Unpack output sequence back to original tensor (forces output length to matches seq_len)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )
        
        # Compute attention scores: shape (batch_size, seq_len)
        attn_scores = self.attention_linear(out).squeeze(-1)
        
        # Mask out padded positions by filling them with -1e9 before softmax
        mask = torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.to(x.device).unsqueeze(1)
        attn_scores = attn_scores.masked_fill(~mask, -1e9)
        
        # Compute temporal attention weights (probability distribution over timesteps)
        attention_weights = torch.softmax(attn_scores, dim=1) # shape (batch_size, seq_len)
        
        # Calculate context vector: weighted sum of LSTM hidden states
        # Shape: (batch_size, lstm_hidden_dim)
        context = torch.sum(out * attention_weights.unsqueeze(-1), dim=1)
        
        # Compute logits via classification head
        logits = self.classifier(context)
        
        return logits, attention_weights

    def get_temporal_attention(self, x: torch.Tensor) -> torch.Tensor:
        """Helper to get attention weights for clinical interpretability/visualization.

        Args:
            x: Input sequence tensor of shape (batch_size, seq_len, input_size).

        Returns:
            torch.Tensor: Attention weights of shape (batch_size, seq_len).
        """
        self.eval()
        with torch.no_grad():
            _, attention_weights = self.forward(x)
        return attention_weights
