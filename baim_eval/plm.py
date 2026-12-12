
"""PLM adapter interface.

ESM2Adapter loads facebook/esm2_t6_8M_UR50D when torch and
transformers are available.

MockPLM lets the pipeline run without downloading a model.
Its scores are synthetic and carry no biological meaning.

ESM-2 zero-shot scoring uses unmasked wild-type marginals:
log p(mutant residue | wild-type context)
- log p(wild-type residue | wild-type context).

These scores measure model-assigned sequence plausibility,
not experimentally measured biological fitness.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from abc import ABC, abstractmethod

import numpy as np

from .task import composition


class PLMAdapter(ABC):
    name: str

    @abstractmethod
    def pooled_embedding(self, seq: str) -> np.ndarray:
        ...

    @abstractmethod
    def zero_shot_score(self, wild_type: str, variant: str) -> float:
        """Higher means greater model-assigned plausibility.

        Must return exactly 0.0 when variant == wild_type.
        """

    def metadata(self) -> dict:
        return {"name": self.name}


class MockPLM(PLMAdapter):
    """Deterministic stand-in for testing the evaluation pipeline.

    Uses a random projection of amino-acid composition.
    Its zero-shot direction is random and has no biological meaning.
    """

    name = "mock-plm-v0"

    def __init__(self, dim=16, noise=0.5, seed=1):
        rng = np.random.default_rng(seed)
        self.proj = rng.normal(size=(20, dim))
        self.dir = rng.normal(size=20)
        self.noise = noise
        self.seed = seed

    def pooled_embedding(self, seq):
        return composition(seq) @ self.proj

    def zero_shot_score(self, wild_type, variant):
        if variant == wild_type:
            return 0.0

        digest = hashlib.sha256(
            f"{self.seed}:{wild_type}:{variant}".encode()
        ).digest()

        h = int.from_bytes(digest[:4], "big") / 2**32

        return float(
            (composition(variant) - composition(wild_type)) @ self.dir
            + self.noise * (h - 0.5)
        )


class ESM2Adapter(PLMAdapter):
    """ESM-2 adapter for embeddings and wild-type marginal scoring.

    Supports:
    1. Mean-pooled last-layer residue embeddings.
    2. Unmasked wild-type marginal substitution scores.

    Supports substitutions only. Insertions and deletions are rejected.
    """

    name = "esm2-8M"

    def __init__(
        self,
        checkpoint="facebook/esm2_t6_8M_UR50D",
        device="auto",
        revision=None,
        cache_size=128,
    ):
        from collections import OrderedDict

        import torch
        from transformers import AutoTokenizer, EsmForMaskedLM

        if (
            not isinstance(cache_size, int)
            or isinstance(cache_size, bool)
            or cache_size < 0
        ):
            raise ValueError(
                "cache_size must be a non-negative integer."
            )

        self.torch = torch
        self.checkpoint = checkpoint
        self.revision = revision
        self.cache_size = cache_size
        self._cache = OrderedDict()

        # Select the available compute device.
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)

        load_kwargs = {}

        if revision is not None:
            load_kwargs["revision"] = revision

        # Load tokenizer and masked-language-model checkpoint.
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            **load_kwargs,
        )

        self.model = EsmForMaskedLM.from_pretrained(
            checkpoint,
            **load_kwargs,
        )

        self.model.to(self.device)
        self.model.eval()

        # Record the actual resolved checkpoint revision when available.
        self.resolved_revision = (
            getattr(self.model.config, "_commit_hash", None)
            or revision
        )

        self.embedding_dim = self.model.config.hidden_size

        # Map standard amino acids to tokenizer token IDs.
        self.amino_acid_ids = {
            aa: self.tokenizer.convert_tokens_to_ids(aa)
            for aa in "ACDEFGHIKLMNPQRSTVWY"
        }

        if any(
            token_id is None
            or token_id == self.tokenizer.unk_token_id
            for token_id in self.amino_acid_ids.values()
        ):
            raise ValueError(
                "Tokenizer does not support all 20 standard amino acids."
            )

    @staticmethod
    def _validate_sequence(seq):
        """Normalize and validate a standard amino-acid sequence."""

        if not isinstance(seq, str):
            raise TypeError(
                "Protein sequence must be a string."
            )

        seq = seq.strip().upper()

        if not seq:
            raise ValueError(
                "Protein sequence cannot be empty."
            )

        valid = set("ACDEFGHIKLMNPQRSTVWY")
        invalid = set(seq) - valid

        if invalid:
            raise ValueError(
                f"Unsupported amino-acid characters: {sorted(invalid)}"
            )

        return seq

    def _tokenize(self, seq):
        """Tokenize one sequence and move tensors to the model device."""

        inputs = self.tokenizer(
            seq,
            return_tensors="pt",
        )

        return {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

    def pooled_embedding(self, seq):
        """Return a mean-pooled last-layer residue embedding."""

        seq = self._validate_sequence(seq)

        # Check the embedding cache.
        if seq in self._cache:
            self._cache.move_to_end(seq)
            return self._cache[seq].copy()

        inputs = self._tokenize(seq)

        # Use the base ESM transformer, not the LM prediction head.
        with self.torch.inference_mode():
            outputs = self.model.esm(**inputs)

        # Single unpadded sequence layout:
        # [BOS] + residue tokens + [EOS]
        residue_embeddings = outputs.last_hidden_state[0, 1:-1, :]

        pooled = residue_embeddings.mean(dim=0)

        embedding = (
            pooled.detach()
            .cpu()
            .numpy()
            .astype("float32")
        )

        # Maintain an in-memory LRU cache.
        if self.cache_size > 0:
            self._cache[seq] = embedding.copy()
            self._cache.move_to_end(seq)

            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

        return embedding

    def zero_shot_score(self, wild_type, variant):
        """Score substitutions using unmasked wild-type marginals.

        For each changed position, calculate:

        log p(mutant residue | wild-type context)
        - log p(wild-type residue | wild-type context)

        The scores are sequence-plausibility estimates, not measured
        biological fitness.
        """

        wild_type = self._validate_sequence(wild_type)
        variant = self._validate_sequence(variant)

        if len(wild_type) != len(variant):
            raise ValueError(
                "Wild type and variant must have equal lengths."
            )

        if wild_type == variant:
            return 0.0

        inputs = self._tokenize(wild_type)

        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[0]

        log_probs = self.torch.log_softmax(
            logits,
            dim=-1,
        )

        score = 0.0

        for i, (wt_aa, var_aa) in enumerate(
            zip(wild_type, variant)
        ):
            if wt_aa == var_aa:
                continue

            # Token position zero is BOS.
            token_position = i + 1

            wt_token_id = self.amino_acid_ids[wt_aa]
            var_token_id = self.amino_acid_ids[var_aa]

            score += (
                log_probs[token_position, var_token_id]
                - log_probs[token_position, wt_token_id]
            ).item()

        return float(score)

    def metadata(self):
        """Return metadata needed to describe an evaluation run."""

        return {
            "name": self.name,
            "checkpoint": self.checkpoint,
            "requested_revision": self.revision,
            "resolved_revision": self.resolved_revision,
            "device": str(self.device),
            "precision": str(
                next(self.model.parameters()).dtype
            ),
            "embedding_dim": self.embedding_dim,
            "pooling": "mean",
            "representation": "last_hidden_state",
            "zero_shot_method": "wild_type_marginals",
            "zero_shot_description": (
                "Unmasked wild-type logits; sum of "
                "mutant-versus-wild-type log-probability differences "
                "at substituted positions."
            ),
            "tokenizer": self.tokenizer.__class__.__name__,
            "torch_version": self.torch.__version__,
            "transformers_version": importlib.metadata.version(
                "transformers"
            ),
            "cache_size": self.cache_size,
        }
