# -*- coding: utf-8 -*-
"""
Models
Created on Tue May 23 15:02:16 2023

Authors: Christian Vedel, [christian-vs@sam.sdu.dk],

Purpose: Defines model classes
"""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn, Tensor
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    _HAS_TORCH = False

try:
    from huggingface_hub import PyTorchModelHubMixin
except ImportError:  # pragma: no cover - optional dependency
    class PyTorchModelHubMixin:  # type: ignore[no-redef]
        pass

try:
    from transformers import (
        XLMRobertaTokenizer,
        CanineTokenizer,
        CanineModel,
        AutoTokenizer,
    )
except ImportError:  # pragma: no cover - optional dependency
    XLMRobertaTokenizer = None  # type: ignore[assignment]
    CanineTokenizer = None  # type: ignore[assignment]
    CanineModel = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

from .layers.decoder import (
    TransformerDecoder,
    compute_canine_downsampled_padding_mask,
)

_ModuleBase = nn.Module if _HAS_TORCH else object


def _require_torch(feature: str) -> None:
    if not _HAS_TORCH:
        raise ImportError(f"PyTorch is required for {feature}, but 'torch' is not installed.")


# Model path from domain
def modelPath(model_domain, model_size = ""):
    if model_domain == "DK_CENSUS":
        mdl = 'Maltehb/danish-bert-botxo' # https://huggingface.co/Maltehb/danish-bert-botxo
    elif model_domain == "EN_MARR_CERT":
        mdl = "bert-base-uncased"
    elif model_domain == "HSN_DATABASE":
        mdl = "GroNLP/bert-base-dutch-cased"
    elif model_domain == "Multilingual":
        if model_size == "base":
            mdl = 'xlm-roberta-base'
        elif model_size == "large":
            mdl = 'xlm-roberta-large'
    elif model_domain == "Multilingual_CANINE":  # Replace "CANINE_MODEL_NAME" with the actual CANINE model name
        mdl = "google/canine-s"
    else:
        raise NotImplementedError("This is not implemented yet")

    return mdl


# Tokenizer
def load_tokenizer(model_domain, model_size = ""):
    mdl = modelPath(model_domain, model_size)

    if mdl in ("xlm-roberta-base", "xlm-roberta-large"):
        if XLMRobertaTokenizer is None:
            raise ImportError("transformers is required for load_tokenizer.")
        tokenizer = XLMRobertaTokenizer.from_pretrained(mdl)
    elif mdl == "google/canine-s":  # Replace "CANINE_MODEL_NAME" with the actual CANINE model name
        if CanineTokenizer is None:
            raise ImportError("transformers is required for load_tokenizer.")
        tokenizer = CanineTokenizer.from_pretrained(mdl)
    else:
        # Consider implementing this
        # tokenizer = BertTokenizer.from_pretrained(MDL)
        raise NotImplementedError("Not implemented")

    return tokenizer


# Update tokenizer
def update_tokenizer(tokenizer, df):
    # Add unseen words
    all_text = ' '.join(df.occ1.tolist())
    words_list = all_text.split()
    unique_words = set(words_list)
    all_lang_words = set(df.lang)
    unique_words.update(all_lang_words)
    unique_words.update("unk") # Unknown language token
    # Add tokens for missing words
    tokenizer.add_tokens(list(unique_words))

    return tokenizer


def getModel(model_domain, model_size = ""):
    mdl = modelPath(model_domain, model_size)

    if model_domain == "Multilingual_CANINE":
        if CanineModel is None:
            raise ImportError("transformers is required for getModel('Multilingual_CANINE').")
        model = CanineModel.from_pretrained(mdl)
    else:
        # model = BertModel.from_pretrained(MDL)
        raise NotImplementedError("Not implemented")

    return model


def _resolve_encoder_hidden_size(encoder: Any) -> int:
    base = getattr(encoder, "base_model", encoder)
    config = getattr(base, "config", None)
    if config is None:
        config = getattr(encoder, "config", None)
    if config is None or not hasattr(config, "hidden_size"):
        raise AttributeError("Encoder is missing config.hidden_size.")
    return int(config.hidden_size)


def _resolve_encoder_downsampling_rate(encoder: Any) -> int | None:
    base = getattr(encoder, "base_model", encoder)
    config = getattr(base, "config", None)
    if config is None:
        config = getattr(encoder, "config", None)
    rate = getattr(config, "downsampling_rate", None)
    return int(rate) if rate is not None else None


# Build the Classifier
class CANINEOccupationClassifier(_ModuleBase):
    # Constructor class
    def __init__(self, n_classes, model_domain, dropout_rate):
        _require_torch("CANINEOccupationClassifier")
        super().__init__()
        self.basemodel = getModel(model_domain)
        self.drop = nn.Dropout(p=dropout_rate)
        self.out = nn.Linear(self.basemodel.config.hidden_size, n_classes)

    def resize_token_embeddings(self, n):
        pass # Do nothing CANINE should never be resized

    # Forward propagaion class
    def forward(self, input_ids, attention_mask):
        outputs = self.basemodel(
          input_ids=input_ids,
          attention_mask=attention_mask
        )
        pooled_output = outputs.pooler_output

        #  Add a dropout layer
        output = self.drop(pooled_output)
        return self.out(output)


class CANINEOccupationClassifier_hub(CANINEOccupationClassifier, PyTorchModelHubMixin):
    ''' Build the Classifier for HF hub
    '''
    def __init__(self, config):
        super().__init__(
            n_classes=config["n_classes"],
            model_domain=config['model_domain'],
            dropout_rate=config['dropout_rate'],
        )


class Seq2SeqOccCANINE(_ModuleBase):
    def __init__(
            self,
            model_domain,
            num_classes: list[int],
            dropout_rate: float | None = None,
            decoder_dim_feedforward: int | None = None,
            use_encoder_padding_mask: bool = False,
            encoder: Any | None = None,
    ):
        _require_torch("Seq2SeqOccCANINE")
        super().__init__()

        self.seq_len: int = len(num_classes)
        self.vocab_size: int = max(num_classes) + 1
        self.dropout_rate: float = dropout_rate if dropout_rate else 0.0
        self.use_encoder_padding_mask: bool = bool(use_encoder_padding_mask)

        self.encoder = encoder if encoder is not None else getModel(model_domain)
        hidden_size = _resolve_encoder_hidden_size(self.encoder)
        self.decoder_dim_feedforward = (
            decoder_dim_feedforward if decoder_dim_feedforward else hidden_size
        )

        self.decoder = TransformerDecoder(
            num_decoder_layers=3,
            emb_size=hidden_size,
            nhead=8,
            vocab_size=self.vocab_size,
            dim_feedforward=self.decoder_dim_feedforward,
            dropout=self.dropout_rate,
        )

    def resize_token_embeddings(self, n):
        pass # Do nothing CANINE should never be resized

    def build_memory_key_padding_mask(
            self,
            attention_mask: Tensor | None,
            memory: Tensor,
    ) -> Tensor | None:
        """Build cross-attention ``memory_key_padding_mask`` ONLY when ``use_encoder_padding_mask=True``."""
        if not self.use_encoder_padding_mask or attention_mask is None:
            return None
        rate = _resolve_encoder_downsampling_rate(self.encoder)
        return compute_canine_downsampled_padding_mask(
            attention_mask,
            memory_len=int(memory.size(1)),
            downsampling_rate=rate,
        )

    def encode(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
    ) -> Tensor:
        encoding = self.encoder( # TODO we could potentially avoiding running, e.g., pooling, as we use prev state
          input_ids=input_ids,
          attention_mask=attention_mask
        )

        return encoding.last_hidden_state

    def decode(
            self,
            memory: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor | None,
            memory_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        out = self.decoder(
            memory,
            target,
            target_mask,
            target_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        return out

    def forward(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor | None,
            memory_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        memory = self.encode(input_ids, attention_mask)
        if memory_key_padding_mask is None and self.use_encoder_padding_mask:
            memory_key_padding_mask = self.build_memory_key_padding_mask(attention_mask, memory)
        out = self.decode(
            memory,
            target,
            target_mask,
            target_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        return out


class Seq2SeqOccCANINE_hub(Seq2SeqOccCANINE, PyTorchModelHubMixin):
    ''' Build the Classifier for HF hub
    '''
    def __init__(self, config):
        super().__init__(
            model_domain=config["model_domain"],
            num_classes=config["num_classes"],
            dropout_rate=config.get("dropout_rate", None),
            decoder_dim_feedforward=config.get("decoder_dim_feedforward", None),
            use_encoder_padding_mask=config.get("use_encoder_padding_mask", False),
        )


class Seq2SeqMixerOccCANINE(Seq2SeqOccCANINE):
    """Seq2Seq + flat multi-label OccCANINE mixer with strictly opt-in PST2 v2 heads.

    Legacy compatibility guarantee:
    - ``use_encoder_padding_mask=False`` (default): cross-attention mask disabled.
    - ``enable_abstention_head=False`` (default): no ``abstention_head`` parameters registered.
    - ``enable_count_head=False`` (default): no ``count_head`` parameters registered.
    - ``forward(..., return_aux=False)`` (default): returns ``(out_seq2seq, out_linear)``.
    Archived checkpoints therefore load with zero architecture or state_dict key mismatches.
    """

    def __init__(
            self,
            model_domain,
            num_classes: list[int],
            num_classes_flat: int,
            dropout_rate: float | None = None,
            decoder_dim_feedforward: int | None = None,
            use_encoder_padding_mask: bool = False,
            enable_abstention_head: bool = False,
            enable_count_head: bool = False,
            count_num_classes: int | None = None,
            slot_capacity: int | None = None,
            encoder: Any | None = None,
            decoder_dropout: float | None = None,
    ):
        from .input_profiles import HARD_MAX_PREDICTED_CODES

        if slot_capacity is not None:
            if (
                isinstance(slot_capacity, bool)
                or not isinstance(slot_capacity, int)
                or slot_capacity < 1
                or slot_capacity > HARD_MAX_PREDICTED_CODES
            ):
                raise ValueError(
                    f"slot_capacity must be within [1, {HARD_MAX_PREDICTED_CODES}], got {slot_capacity!r}."
                )
        super().__init__(
            model_domain=model_domain,
            num_classes=num_classes,
            dropout_rate=dropout_rate if decoder_dropout is None else decoder_dropout,
            decoder_dim_feedforward=decoder_dim_feedforward,
            use_encoder_padding_mask=use_encoder_padding_mask,
            encoder=encoder,
        )

        hidden_size = _resolve_encoder_hidden_size(self.encoder)

        self.linear_decoder = nn.Linear(
            hidden_size,
            num_classes_flat,
        )
        self.linear_decoder_drop = nn.Dropout(p=dropout_rate or 0.0)

        self.slot_capacity: int | None = None if slot_capacity is None else int(slot_capacity)
        self.enable_abstention_head: bool = bool(enable_abstention_head)
        self.enable_count_head: bool = bool(enable_count_head)
        max_count_classes = HARD_MAX_PREDICTED_CODES + 1
        self.count_num_classes: int | None = (
            int(count_num_classes)
            if count_num_classes is not None
            else (
                (self.slot_capacity + 1)
                if (self.enable_count_head and self.slot_capacity is not None)
                else (max_count_classes if self.enable_count_head else None)
            )
        )

        # Strictly opt-in auxiliary heads on pooled CANINE features (None when disabled
        # so default state_dict matches archived checkpoints identically).
        if self.enable_abstention_head:
            self.abstention_head: nn.Module | None = nn.Linear(hidden_size, 1)
        else:
            self.abstention_head = None

        if self.enable_count_head:
            if (
                self.count_num_classes is None
                or isinstance(count_num_classes, bool)
                or self.count_num_classes < 2
                or self.count_num_classes > max_count_classes
            ):
                raise ValueError(
                    f"count_num_classes must be within [2, {max_count_classes}] (counts 0..{HARD_MAX_PREDICTED_CODES}) "
                    f"when enable_count_head=True, got {self.count_num_classes}."
                )
            # Predicts distinct-code count from pooled input features ONLY (never fed true count).
            self.count_head: nn.Module | None = nn.Linear(hidden_size, self.count_num_classes)
        else:
            self.count_head = None

    def encode(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        encoding = self.encoder(
          input_ids=input_ids,
          attention_mask=attention_mask
        )

        return encoding.last_hidden_state, encoding.pooler_output

    def predict_auxiliary_from_pooled(
            self,
            pooled_memory: Tensor,
    ) -> dict[str, Tensor | None]:
        """Compute optional abstention and distinct-count logits from pooled CANINE features."""
        pooled_drop = self.linear_decoder_drop(pooled_memory)
        abstention_logits = (
            self.abstention_head(pooled_drop).squeeze(-1)
            if self.abstention_head is not None
            else None
        )
        count_logits = (
            self.count_head(pooled_drop)
            if self.count_head is not None
            else None
        )
        return {
            "abstention_logits": abstention_logits,
            "count_logits": count_logits,
            "pooled_memory": pooled_memory,
        }

    def forward_linear(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
    ) -> Tensor:
        ''' Helper method for forward pass not dependent on targets.
        Useful in cases where only the linear decoder outputs are
        needed.

        '''
        _, pooled_memory = self.encode(input_ids, attention_mask)

        out_linear = self.linear_decoder(pooled_memory)
        out_linear = self.linear_decoder_drop(out_linear)

        return out_linear

    def forward_abstention(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
    ) -> Tensor:
        """Return N4 binary abstention logits ``[B]`` from pooled CANINE features."""
        if self.abstention_head is None:
            raise ValueError(
                "Abstention head is disabled. Initialize Seq2SeqMixerOccCANINE with "
                "enable_abstention_head=True."
            )
        _, pooled_memory = self.encode(input_ids, attention_mask)
        return self.abstention_head(self.linear_decoder_drop(pooled_memory)).squeeze(-1)

    def forward_count(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
    ) -> Tensor:
        """Return E2 distinct-code count logits ``[B, count_num_classes]`` from pooled features."""
        if self.count_head is None:
            raise ValueError(
                "Count head is disabled. Initialize Seq2SeqMixerOccCANINE with "
                "enable_count_head=True."
            )
        _, pooled_memory = self.encode(input_ids, attention_mask)
        return self.count_head(self.linear_decoder_drop(pooled_memory))

    def forward(
            self,
            input_ids: Tensor,
            attention_mask: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor | None,
            memory_key_padding_mask: Tensor | None = None,
            return_aux: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, Tensor | None]]:
        memory, pooled_memory = self.encode(input_ids, attention_mask)

        if memory_key_padding_mask is None and self.use_encoder_padding_mask:
            memory_key_padding_mask = self.build_memory_key_padding_mask(attention_mask, memory)

        out_seq2seq = self.decode(
            memory,
            target,
            target_mask,
            target_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        out_linear = self.linear_decoder(pooled_memory)
        out_linear = self.linear_decoder_drop(out_linear)

        if return_aux:
            aux = self.predict_auxiliary_from_pooled(pooled_memory)
            return out_seq2seq, out_linear, aux

        return out_seq2seq, out_linear


class Seq2SeqMixerOccCANINE_hub(Seq2SeqMixerOccCANINE, PyTorchModelHubMixin):
    ''' Build the Classifier for HF hub
    '''
    def __init__(self, config):
        super().__init__(
            model_domain=config["model_domain"],
            num_classes=config["num_classes"],
            num_classes_flat=config["num_classes_flat"],
            dropout_rate=config.get("dropout_rate", None),
            decoder_dim_feedforward=config.get("decoder_dim_feedforward", None),
            use_encoder_padding_mask=config.get("use_encoder_padding_mask", False),
            enable_abstention_head=config.get("enable_abstention_head", False),
            enable_count_head=config.get("enable_count_head", False),
            count_num_classes=config.get("count_num_classes", None),
            slot_capacity=config.get("slot_capacity", None),
        )


# Load model from checkpoint
def load_model_from_checkpoint(checkpoint_path, model, model_domain):
    _require_torch("load_model_from_checkpoint")
    # Handle string
    if checkpoint_path.endswith(".bin"):
        checkpoint_path = checkpoint_path[:-4]  # Remove the ".bin" extension

    if model_domain == "Multilingual":
        # Load updated tokenizer
        tokenizer_save_path = checkpoint_path + '_tokenizer'
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_save_path)
    elif model_domain == "Multilingual_CANINE":
        tokenizer = load_tokenizer(model_domain)
    else:
        raise NotImplementedError("Not implemented")

    # Adapt model size to the tokenizer size:
    model.resize_token_embeddings(len(tokenizer))

    # Load model state on CPU first
    loaded_state = torch.load(checkpoint_path + ".bin", map_location="cpu", weights_only=False)
    model.load_state_dict(loaded_state)

    return model, tokenizer
