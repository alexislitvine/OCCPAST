from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import torch
    from torch import nn, Tensor
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    _HAS_TORCH = False


_ModuleBase = nn.Module if _HAS_TORCH else object


def _compute_downsampling_windows(
    src_len: int,
    memory_len: int,
    downsampling_rate: int | None = None,
) -> list[tuple[int, int]]:
    """Map each memory position ``m`` in ``[0, memory_len)`` to input token span ``[start, end)``.

    Matches CANINE's strided downsampling convolution while handling:
    - Exact 1-to-1 length (``memory_len == src_len``, e.g., CANINE upsampled ``last_hidden_state``).
    - Exact integer downsampling ratio (e.g., ``128 -> 32`` with rate 4).
    - Short / non-divisible inputs (e.g., ``src_len=3, memory_len=1``, ``src_len=10, memory_len=3``).
    - Defensive ``memory_len > src_len`` (extra trailing positions receive empty span ``(src_len, src_len)``
      so they are marked as padding).
    """
    if src_len <= 0:
        raise ValueError(f"src_len must be >= 1, got {src_len}.")
    if memory_len <= 0:
        raise ValueError(f"memory_len must be >= 1, got {memory_len}.")

    if memory_len == src_len:
        return [(m, m + 1) for m in range(memory_len)]

    if memory_len > src_len:
        return [
            (m, m + 1) if m < src_len else (src_len, src_len)
            for m in range(memory_len)
        ]

    # Downsampled: memory_len < src_len
    if downsampling_rate is not None:
        rate = int(downsampling_rate)
        if rate < 1:
            raise ValueError(f"downsampling_rate must be >= 1, got {downsampling_rate}.")
        if (memory_len - 1) * rate < src_len:
            windows: list[tuple[int, int]] = []
            for m in range(memory_len):
                start = m * rate
                end = min((m + 1) * rate, src_len)
                windows.append((start, end))
            return windows

    if src_len % memory_len == 0:
        rate = src_len // memory_len
        return [(m * rate, (m + 1) * rate) for m in range(memory_len)]

    ceil_rate = math.ceil(src_len / memory_len)
    if (memory_len - 1) * ceil_rate < src_len:
        return [
            (m * ceil_rate, min((m + 1) * ceil_rate, src_len))
            for m in range(memory_len)
        ]

    # Proportional partition ensuring every memory position covers at least 1 input token
    # and the full [0, src_len) interval is covered without gaps.
    windows = []
    for m in range(memory_len):
        start = (m * src_len) // memory_len
        end = ((m + 1) * src_len) // memory_len
        if end <= start:
            end = min(start + 1, src_len)
        windows.append((start, end))
    return windows


def compute_canine_downsampled_padding_mask(
    input_attention_mask: Any,
    memory_len: int,
    *,
    downsampling_rate: int | None = None,
) -> Any:
    """Compute cross-attention ``memory_key_padding_mask`` from ``input_attention_mask``.

    Conventions:
    - Input ``input_attention_mask`` uses HuggingFace convention: ``1``/``True`` = valid token,
      ``0``/``False`` = padding token, shape ``(B, src_len)`` or ``(src_len,)``.
    - Output ``memory_key_padding_mask`` uses PyTorch ``MultiheadAttention`` convention:
      ``True`` = IGNORE/PADDED, ``False`` = ATTEND/VALID, shape ``(B, memory_len)`` or
      ``(memory_len,)`` matching the input dimensionality.
    - A downsampled memory position is VALID (``False``) iff ANY input token in its receptive
      window is valid.
    - Safety guard: if a row has zero valid tokens (all-padded input), position ``0`` is kept
      unmasked (``False``) so cross-attention softmax never produces NaNs.

    Supports both ``torch.Tensor`` (preserving device) and NumPy/Python sequences.
    """
    is_torch_input = _HAS_TORCH and torch is not None and isinstance(input_attention_mask, torch.Tensor)

    if is_torch_input:
        mask_t = input_attention_mask
        squeeze_1d = mask_t.ndim == 1
        if squeeze_1d:
            mask_2d = mask_t.unsqueeze(0)
        elif mask_t.ndim == 2:
            mask_2d = mask_t
        else:
            raise ValueError(
                f"Expected 1D or 2D input_attention_mask, got shape {tuple(mask_t.shape)}."
            )

        batch_size, src_len = int(mask_2d.size(0)), int(mask_2d.size(1))
        valid_src = mask_2d > 0
        mem_len = int(memory_len)
        windows = _compute_downsampling_windows(src_len, mem_len, downsampling_rate=downsampling_rate)

        if mem_len == src_len:
            pad_mask = ~valid_src
        elif mem_len < src_len and src_len % mem_len == 0 and (
            downsampling_rate is None or int(downsampling_rate) == (src_len // mem_len)
        ):
            rate = src_len // mem_len
            pad_mask = ~valid_src.reshape(batch_size, mem_len, rate).any(dim=-1)
        else:
            valid_mem = torch.zeros((batch_size, mem_len), dtype=torch.bool, device=mask_2d.device)
            for m, (start, end) in enumerate(windows):
                if end > start:
                    valid_mem[:, m] = valid_src[:, start:end].any(dim=-1)
            pad_mask = ~valid_mem

        # Prevent all-True rows that would yield NaN in MultiheadAttention softmax.
        if batch_size > 0:
            all_masked = pad_mask.all(dim=1)
            if all_masked.any():
                pad_mask = pad_mask.clone()
                pad_mask[all_masked, 0] = False

        return pad_mask.squeeze(0) if squeeze_1d else pad_mask

    # Pure-Python / NumPy path
    arr = np.asarray(input_attention_mask)
    squeeze_1d = arr.ndim == 1
    if squeeze_1d:
        arr_2d = arr[np.newaxis, :]
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise ValueError(f"Expected 1D or 2D input_attention_mask, got shape {arr.shape}.")

    batch_size, src_len = arr_2d.shape
    valid_src_np = arr_2d > 0
    mem_len = int(memory_len)
    windows = _compute_downsampling_windows(src_len, mem_len, downsampling_rate=downsampling_rate)

    if mem_len == src_len:
        pad_mask_np = ~valid_src_np
    else:
        valid_mem_np = np.zeros((batch_size, mem_len), dtype=bool)
        for m, (start, end) in enumerate(windows):
            if end > start:
                valid_mem_np[:, m] = np.any(valid_src_np[:, start:end], axis=-1)
        pad_mask_np = ~valid_mem_np

    if batch_size > 0:
        all_masked_np = np.all(pad_mask_np, axis=1)
        if np.any(all_masked_np):
            pad_mask_np = pad_mask_np.copy()
            pad_mask_np[all_masked_np, 0] = False

    return pad_mask_np[0] if squeeze_1d else pad_mask_np


def _require_torch(cls_name: str) -> None:
    if not _HAS_TORCH:
        raise ImportError(f"PyTorch is required to instantiate {cls_name}, but 'torch' is not installed.")


class TokenEmbedding(_ModuleBase):
    def __init__(self, vocab_size: int, emb_size: int):
        _require_torch("TokenEmbedding")
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.emb_size = emb_size

    def forward(self, tokens: Tensor):
        return self.embedding(tokens.long()) * math.sqrt(self.emb_size)


class PositionalEncoding(_ModuleBase):
    def __init__(
            self,
            emb_size: int,
            dropout: float,
            maxlen: int = 128, # TODO tune/allow to pass arg
            ):
        _require_torch("PositionalEncoding")
        super().__init__()
        den = torch.exp(- torch.arange(0, emb_size, 2) * math.log(10000) / emb_size) # pylint: disable=E1101
        pos = torch.arange(0, maxlen).reshape(maxlen, 1) # pylint: disable=E1101
        pos_embedding = torch.zeros((maxlen, emb_size)) # pylint: disable=E1101
        pos_embedding[:, 0::2] = torch.sin(pos * den) # pylint: disable=E1101
        pos_embedding[:, 1::2] = torch.cos(pos * den) # pylint: disable=E1101
        pos_embedding = pos_embedding.unsqueeze(-2)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_embedding', pos_embedding)

    def forward(self, token_embedding: Tensor):
        return self.dropout(token_embedding + self.pos_embedding[:token_embedding.size(0), :])


class TransformerDecoder(_ModuleBase):
    '''
    Decode sequence, such as the representation of a string by CANINE.
    Uses a vanilla transformer decoder architecture.

    Optionally accepts ``memory_key_padding_mask`` (shape ``[B, memory_len]``,
    bool where ``True`` = ignore padded encoder positions) for cross-attention.
    Defaults to ``None`` to preserve exact legacy checkpoint behavior.
    '''
    def __init__(
            self,
            num_decoder_layers: int,
            emb_size: int,
            nhead: int,
            vocab_size: int,
            dim_feedforward: int = 512,
            dropout: float = 0.1,
            ):
        _require_torch("TransformerDecoder")
        super().__init__()

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=emb_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            )

        self.token_emb = TokenEmbedding(vocab_size, emb_size)
        self.positional_encoding = PositionalEncoding(emb_size, dropout=dropout)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        self.head = nn.Linear(emb_size, vocab_size)

    def forward_features( # pylint: disable=C0116
            self,
            memory: Tensor, # i.e., input encoded by CANINE
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor | None,
            memory_key_padding_mask: Tensor | None = None,
            ) -> Tensor:
        memory = memory.permute(1, 0, 2) # (B, Seq[mem], Features) -> (Seq[mem], B, Features)
        target = target.permute(1, 0) # (B, Seq[target]) -> (Seq[target], B)

        target_emb = self.positional_encoding(self.token_emb(target)) # (Seq[target], B, Features)
        decoder_out = self.decoder(
            tgt=target_emb,
            memory=memory,
            tgt_mask=target_mask,
            memory_mask=None,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            ) # (Seq[target], B, Features)

        return decoder_out.permute(1, 0, 2) # (B, Seq[target], Features)

    def forward( # pylint: disable=C0116
            self,
            memory: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor | None,
            memory_key_padding_mask: Tensor | None = None,
            ) -> Tensor:
        out = self.forward_features(
            memory,
            target,
            target_mask,
            target_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        out = self.head(out) # (B, Seq[target], vocab_size)

        return out
