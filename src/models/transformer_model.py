import math
import torch
import torch.nn as nn
from typing import Tuple, Optional

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for adding sequential ordering context to Transformer inputs."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        """Initializes the Positional Encoding matrix.

        Args:
            d_model: Dimensionality of the model representations.
            max_len: Maximum sequence length expected.
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds positional encodings to token embeddings.

        Args:
            x: Input embeddings of shape (batch_size, seq_len, d_model).

        Returns:
            torch.Tensor: Position-enriched embeddings of shape (batch_size, seq_len, d_model).
        """
        return x + self.pe[:, :x.size(1)]


class TransformerEncoderLayerWithAttention(nn.Module):
    """Custom Transformer Encoder Layer that exposes self-attention weights for explainability."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int = 512, dropout: float = 0.1
    ) -> None:
        """Initializes the encoder layer components.

        Args:
            d_model: Representation dimension size.
            nhead: Number of attention heads.
            dim_feedforward: Feedforward network dimension size.
            dropout: Dropout rate.
        """
        super().__init__()
        # Use MultiheadAttention with need_weights=True
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self, src: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs the encoder layer computations.

        Args:
            src: Representation tensor of shape (batch_size, seq_len, d_model).
            src_key_padding_mask: Boolean tensor of shape (batch_size, seq_len) masking padded keys.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - layer outputs of shape (batch_size, seq_len, d_model)
                - attention weights of shape (batch_size, seq_len, seq_len)
        """
        # Self-attention sub-layer
        attn_output, attn_weights = self.self_attn(
            query=src,
            key=src,
            value=src,
            key_padding_mask=src_key_padding_mask,
            need_weights=True
        )
        src = src + self.dropout1(attn_output)
        src = self.norm1(src)

        # Feedforward sub-layer
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src, attn_weights


class ClinicalTransformer(nn.Module):
    """Transformer sequence classifier for tokenized clinical event sequences."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        max_seq_len: int = 256,
        n_classes: int = 1,
        dropout: float = 0.1
    ) -> None:
        """Initializes the ClinicalTransformer model.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            d_model: Dimensionality of embeddings and hidden representations.
            nhead: Number of attention heads in multi-head attention.
            num_layers: Number of encoder layers stacked.
            max_seq_len: Maximum sequence length.
            n_classes: Number of classification targets.
            dropout: Dropout probability.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)

        self.layers = nn.ModuleList([
            TransformerEncoderLayerWithAttention(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=512,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes)
        )

    def forward(
        self, token_ids: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the Transformer model.

        Args:
            token_ids: Token ID sequences of shape (batch_size, seq_len).
            padding_mask: Optional boolean padding mask of shape (batch_size, seq_len)
                          (True indicates padding tokens). If not provided, computed from token_ids.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - logits of shape (batch_size, n_classes)
                - attention_weights from the last layer, of shape (batch_size, seq_len, seq_len)
        """
        # Automatically determine padding mask if not provided
        if padding_mask is None:
            # Mask is True for token_ids == 0 (PAD)
            padding_mask = (token_ids == 0)

        # Embedding & Positional Encodings
        x = self.embedding(token_ids)  # shape: (batch_size, seq_len, d_model)
        x = self.pos_encoder(x)

        # Forward pass through encoder layers
        attn_weights = None
        for layer in self.layers:
            x, attn_weights = layer(x, src_key_padding_mask=padding_mask)

        # CLS token pooling (hidden representation at index 0)
        # Shape: (batch_size, d_model)
        cls_representation = x[:, 0, :]

        # Classification
        logits = self.classifier(cls_representation)

        return logits, attn_weights
