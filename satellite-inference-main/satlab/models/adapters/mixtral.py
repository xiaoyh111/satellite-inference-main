import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, DynamicCache
from transformers.models.mixtral.modeling_mixtral import (
    MixtralAttention,
    MixtralRMSNorm,
    MixtralRotaryEmbedding,
    MixtralTopKRouter,
)
from satlab.models.loader import Weights


def _prepare_mixtral_config(root, max_context=None):
    c = AutoConfig.from_pretrained(root, local_files_only=True)
    if c.model_type != "mixtral":
        raise ValueError("Mixtral stage requires a mixtral checkpoint")
    sw = getattr(c, "sliding_window", None)
    if sw is not None:
        if max_context is not None and sw < max_context:
            raise ValueError(f"Mixtral sliding_window ({sw}) is smaller than max_context ({max_context})")
        c.sliding_window = None
    c._attn_implementation = "eager"
    return c


class MixtralExpertMLP(nn.Module):
    """Per-expert SwiGLU FFN matching checkpoint keys block_sparse_moe.experts.{i}.{w1,w2,w3}.weight."""

    def __init__(self, config):
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

    def forward(self, hidden_states):
        return self.w2(F.silu(self.w1(hidden_states)) * self.w3(hidden_states))


class LocalMixtralSparseMoeBlock(nn.Module):
    """Standard Mixtral Top-K sparse MoE block assembled from per-expert checkpoint keys."""

    def __init__(self, config):
        super().__init__()
        self.gate = MixtralTopKRouter(config)
        self.experts = nn.ModuleList(
            MixtralExpertMLP(config) for _ in range(config.num_local_experts)
        )

    def forward(self, hidden_states):
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        _, scores, indices = self.gate(flat)
        output = torch.zeros_like(flat)
        for expert_index, expert in enumerate(self.experts):
            mask = indices == expert_index
            if not mask.any():
                continue
            tokens, slots = torch.where(mask)
            expert_out = expert(flat[tokens])
            output.index_add_(0, tokens, expert_out * scores[tokens, slots, None].to(expert_out.dtype))
        return output.reshape(shape)


class MixtralLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = MixtralAttention(config, layer_idx)
        self.block_sparse_moe = LocalMixtralSparseMoeBlock(config)
        self.input_layernorm = MixtralRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MixtralRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, position_embeddings=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.block_sparse_moe(hidden_states)
        return residual + hidden_states


class MixtralStage:
    """A normal contiguous decoder stage for a Mixtral MoE checkpoint."""

    def __init__(self, rank, cfg, root):
        self.config = c = _prepare_mixtral_config(root, cfg.get("max_context"))
        counts = cfg["layers"]
        if min(counts) < 1 or sum(counts) != c.num_hidden_layers:
            raise ValueError("Layer partition does not match checkpoint")
        self.dtype = getattr(torch, cfg["dtype"])
        self.first, self.last = rank == 1, rank == len(counts)
        start = sum(counts[:rank - 1])
        self.indices = range(start, start + counts[rank - 1])
        weights = Weights(root)
        self.layers = nn.ModuleList()
        for index in self.indices:
            layer = MixtralLayer(c, index)
            self.layers.append(weights.load(layer, f"model.layers.{index}", self.dtype))
        if self.first:
            embedding = nn.Embedding(c.vocab_size, c.hidden_size)
            self.embedding = weights.load(embedding, "model.embed_tokens", self.dtype)
        if self.last:
            norm = MixtralRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self.norm = weights.load(norm, "model.norm", self.dtype)
            self.head = weights.load(
                head, "lm_head", self.dtype,
                "model.embed_tokens" if getattr(c, "tie_word_embeddings", False) else None,
            )
        self.rotary = MixtralRotaryEmbedding(c).to("cuda")
        self.cache = {}

    async def step(self, rid, pos, n, data, dispatch=None):
        with torch.inference_mode():
            c = self.config
            if pos == 0:
                if rid in self.cache:
                    raise ValueError("duplicate prefill")
                self.cache[rid] = (0, DynamicCache(config=c))
            expected, cache = self.cache[rid]
            if expected != pos:
                raise ValueError(f"KV position {expected} != {pos}")
            if self.first:
                x = self.embedding(torch.tensor([data], dtype=torch.long, device="cuda"))
            else:
                x = torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(1, n, c.hidden_size).to("cuda")
            positions = torch.arange(pos, pos + n, device="cuda").unsqueeze(0)
            rope = self.rotary(x, positions)
            mask = None
            if n > 1:
                future = torch.arange(pos + n, device="cuda")[None, :] > positions.T
                mask = torch.zeros((n, pos + n), dtype=self.dtype, device="cuda").masked_fill_(
                    future, torch.finfo(self.dtype).min)[None, None, :, :]
            for layer in self.layers:
                x = layer(x, attention_mask=mask, position_ids=positions,
                          position_embeddings=rope, past_key_values=cache, use_cache=True)
            self.cache[rid] = (pos + n, cache)
            if self.last:
                return int(self.head(self.norm(x[:, -1, :])).argmax(-1).item())
            return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _moe_splits(cfg):
    moe = cfg.get("moe") or {}
    if moe.get("splits"):
        return moe["splits"]
    if "layer" in moe:
        return [{
            "layer": moe["layer"],
            "gateway": moe.get("gateway"),
            "experts": moe.get("experts", []),
            "join": moe.get("join"),
        }]
    return []


def _resolve_gateway_layer(rank, cfg, node=None):
    splits = _moe_splits(cfg)
    if node is not None:
        for split in splits:
            if split.get("gateway") == node:
                return int(split["layer"]) - 1
    counts = cfg.get("layers")
    if isinstance(counts, list) and 1 <= rank <= len(counts):
        if counts[rank - 1] == 1:
            return sum(counts[: rank - 1])
    if len(splits) == 1:
        return int(splits[0]["layer"]) - 1
    raise ValueError(f"Cannot resolve Mixtral gateway split layer for rank={rank}, node={node}")


class MixtralRouterStage:
    """Gateway satellite: executes self-attention, norms, and Top-K router of its split layer."""

    def __init__(self, rank, cfg, root, node=None):
        self.config = c = _prepare_mixtral_config(root, cfg.get("max_context"))
        self.layer = _resolve_gateway_layer(rank, cfg, node=node)
        if not 0 <= self.layer < c.num_hidden_layers:
            raise ValueError(f"split layer {self.layer + 1} outside checkpoint")
        self.dtype = getattr(torch, cfg["dtype"])
        self.first = (rank == 1)
        self.indices = [self.layer]
        weights = Weights(root)
        if self.first:
            embedding = nn.Embedding(c.vocab_size, c.hidden_size)
            self.embedding = weights.load(embedding, "model.embed_tokens", self.dtype)
        self.self_attn = MixtralAttention(c, self.layer)
        self.input_layernorm = MixtralRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = MixtralRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.gate = MixtralTopKRouter(c)
        prefix = f"model.layers.{self.layer}"
        weights.load(self.self_attn, prefix + ".self_attn", self.dtype)
        weights.load(self.input_layernorm, prefix + ".input_layernorm", self.dtype)
        weights.load(self.post_attention_layernorm, prefix + ".post_attention_layernorm", self.dtype)
        weights.load(self.gate, prefix + ".block_sparse_moe.gate", self.dtype)
        self.rotary = MixtralRotaryEmbedding(c).to("cuda")
        self.cache = {}

    async def step(self, rid, pos, n, data, dispatch=None):
        with torch.inference_mode():
            c = self.config
            if pos == 0:
                if rid in self.cache:
                    raise ValueError("duplicate prefill")
                self.cache[rid] = (0, DynamicCache(config=c))
            expected, cache = self.cache[rid]
            if expected != pos:
                raise ValueError(f"KV position {expected} != {pos}")
            if isinstance(data, torch.Tensor):
                x = data.to(device="cuda", dtype=self.dtype)
            elif self.first and isinstance(data, list):
                x = self.embedding(torch.tensor([data], dtype=torch.long, device="cuda"))
            else:
                x = torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(1, n, c.hidden_size).to("cuda")
            positions = torch.arange(pos, pos + n, device="cuda").unsqueeze(0)
            rope = self.rotary(x, positions)
            mask = None
            if n > 1:
                future = torch.arange(pos + n, device="cuda")[None, :] > positions.T
                mask = torch.zeros((n, pos + n), dtype=self.dtype, device="cuda").masked_fill_(
                    future, torch.finfo(self.dtype).min)[None, None, :, :]
            residual = x
            hidden = self.input_layernorm(x)
            hidden, _ = self.self_attn(
                hidden, position_embeddings=rope, attention_mask=mask,
                position_ids=positions, past_key_values=cache, use_cache=True)
            hidden = residual + hidden
            z = self.post_attention_layernorm(hidden)
            flat = z.reshape(-1, c.hidden_size)
            _, scores, indices = self.gate(flat)
            self.cache[rid] = (pos + n, cache)
            return hidden, z, scores, indices


class MixtralGatewayJoinStage(MixtralRouterStage):
    """Chained gateway_join satellite: combines previous split layer and runs this layer's attention + Top-K router.

    In full-layer split mode, rank=1 additionally owns embed_tokens (for L1 ingress) and norm+lm_head (for L_L final join).
    """

    def __init__(self, rank, cfg, root, node=None):
        super().__init__(rank, cfg, root, node=node)
        self.final_join = bool((cfg.get("moe") or {}).get("full_split") and rank == 1)
        if self.final_join:
            c = self.config
            weights = Weights(root)
            norm = MixtralRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self.norm = weights.load(norm, "model.norm", self.dtype)
            self.head = weights.load(
                head, "lm_head", self.dtype,
                "model.embed_tokens" if getattr(c, "tie_word_embeddings", False) else None,
            )

    def finalize_token(self, x):
        if not self.final_join:
            raise ValueError("finalize_token is only valid on the rank-1 full-split gateway_join stage")
        with torch.inference_mode():
            return int(self.head(self.norm(x[:, -1, :])).argmax(-1).item())


class MixtralJoinStage:
    """Join satellite: receives combined split-layer output and runs subsequent contiguous layers."""

    def __init__(self, rank, cfg, root):
        self.config = c = _prepare_mixtral_config(root, cfg.get("max_context"))
        counts = cfg["layers"]
        if min(counts) < 1 or sum(counts) != c.num_hidden_layers:
            raise ValueError("Layer partition does not match checkpoint")
        self.dtype = getattr(torch, cfg["dtype"])
        self.first, self.last = rank == 1, rank == len(counts)
        start = sum(counts[:rank - 1])
        self.indices = range(start, start + counts[rank - 1])
        weights = Weights(root)
        self.layers = nn.ModuleList()
        for index in self.indices:
            layer = MixtralLayer(c, index)
            self.layers.append(weights.load(layer, f"model.layers.{index}", self.dtype))
        if self.first:
            embedding = nn.Embedding(c.vocab_size, c.hidden_size)
            self.embedding = weights.load(embedding, "model.embed_tokens", self.dtype)
        if self.last:
            norm = MixtralRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self.norm = weights.load(norm, "model.norm", self.dtype)
            self.head = weights.load(
                head, "lm_head", self.dtype,
                "model.embed_tokens" if getattr(c, "tie_word_embeddings", False) else None,
            )
        self.rotary = MixtralRotaryEmbedding(c).to("cuda")
        self.cache = {}

    async def join_step(self, rid, pos, n, x):
        with torch.inference_mode():
            c = self.config
            if pos == 0:
                if rid in self.cache:
                    raise ValueError("duplicate prefill")
                self.cache[rid] = (0, DynamicCache(config=c))
            expected, cache = self.cache[rid]
            if expected != pos:
                raise ValueError(f"KV position {expected} != {pos}")
            positions = torch.arange(pos, pos + n, device="cuda").unsqueeze(0)
            rope = self.rotary(x, positions)
            mask = None
            if n > 1:
                future = torch.arange(pos + n, device="cuda")[None, :] > positions.T
                mask = torch.zeros((n, pos + n), dtype=self.dtype, device="cuda").masked_fill_(
                    future, torch.finfo(self.dtype).min)[None, None, :, :]
            for layer in self.layers:
                x = layer(x, attention_mask=mask, position_ids=positions,
                          position_embeddings=rope, past_key_values=cache, use_cache=True)
            self.cache[rid] = (pos + n, cache)
            if self.last:
                return int(self.head(self.norm(x[:, -1, :])).argmax(-1).item())
            return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()


class MixtralExpertStage:
    """Expert satellite: hosts a single FFN expert of its assigned split layer."""

    def __init__(self, node, cfg, root):
        self.config = c = _prepare_mixtral_config(root, cfg.get("max_context"))
        found = None
        for split in _moe_splits(cfg):
            if node in split.get("experts", []):
                found = (int(split["layer"]) - 1, split["experts"].index(node))
                break
        if found is None:
            raise ValueError(f"Satellite S{node} not found in any moe split experts list")
        self.layer, self.expert = found
        self.dtype = getattr(torch, cfg["dtype"])
        self.indices = []
        weights = Weights(root)
        self.mlp = MixtralExpertMLP(c)
        weights.load(self.mlp, f"model.layers.{self.layer}.block_sparse_moe.experts.{self.expert}", self.dtype)
        self.cache = {}

    def expert_step(self, data, count, hidden):
        with torch.inference_mode():
            x = torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(count, hidden).to("cuda")
            y = self.mlp(x)
            return y.contiguous().view(torch.uint8).cpu().numpy().tobytes()


Stage = MixtralStage
RouterStage = MixtralRouterStage
GatewayJoinStage = MixtralGatewayJoinStage
JoinStage = MixtralJoinStage
ExpertStage = MixtralExpertStage
