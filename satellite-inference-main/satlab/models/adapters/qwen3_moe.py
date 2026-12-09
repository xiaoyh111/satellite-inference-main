import torch
import torch.nn as nn
from transformers import AutoConfig, DynamicCache
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeMLP,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
    Qwen3MoeTopKRouter,
)
from satlab.models.loader import Weights


class LocalMoEBlock(nn.Module):
    """The original Qwen3Moe sparse block, assembled from per-expert checkpoint keys."""

    def __init__(self, config):
        super().__init__()
        self.gate = Qwen3MoeTopKRouter(config)
        self.experts = nn.ModuleList(
            Qwen3MoeMLP(config, config.moe_intermediate_size)
            for _ in range(config.num_experts)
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


class Qwen3MoeLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Qwen3MoeAttention(config, layer_idx)
        self.mlp = LocalMoEBlock(config)
        self.input_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, position_embeddings=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3MoeStage:
    """A normal contiguous decoder stage for the Qwen3Moe checkpoint."""

    def __init__(self, rank, cfg, root):
        self.config = c = AutoConfig.from_pretrained(root, local_files_only=True)
        if c.model_type != "qwen3_moe":
            raise ValueError("Qwen3Moe stage requires a qwen3_moe checkpoint")
        counts = cfg["layers"]
        if min(counts) < 1 or sum(counts) != c.num_hidden_layers:
            raise ValueError("Layer partition does not match checkpoint")
        c._attn_implementation = "eager"
        self.dtype = getattr(torch, cfg["dtype"])
        self.first, self.last = rank == 1, rank == len(counts)
        start = sum(counts[:rank-1])
        self.indices = range(start, start + counts[rank-1])
        weights = Weights(root)
        self.layers = nn.ModuleList()
        for index in self.indices:
            layer = Qwen3MoeLayer(c, index)
            self.layers.append(weights.load(layer, f"model.layers.{index}", self.dtype))
        if self.first:
            embedding = nn.Embedding(c.vocab_size, c.hidden_size)
            self.embedding = weights.load(embedding, "model.embed_tokens", self.dtype)
        if self.last:
            norm = Qwen3MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self.norm = weights.load(norm, "model.norm", self.dtype)
            self.head = weights.load(head, "lm_head", self.dtype,
                                     "model.embed_tokens" if c.tie_word_embeddings else None)
        self.rotary = Qwen3MoeRotaryEmbedding(c).to("cuda")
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
            positions = torch.arange(pos, pos+n, device="cuda").unsqueeze(0)
            rope = self.rotary(x, positions)
            mask = None
            if n > 1:
                future = torch.arange(pos+n, device="cuda")[None, :] > positions.T
                mask = torch.zeros((n, pos+n), dtype=self.dtype, device="cuda").masked_fill_(
                    future, torch.finfo(self.dtype).min)[None, None, :, :]
            for layer in self.layers:
                x = layer(x, attention_mask=mask, position_ids=positions,
                          position_embeddings=rope, past_key_values=cache, use_cache=True)
            self.cache[rid] = (pos+n, cache)
            if self.last:
                return int(self.head(self.norm(x[:, -1, :])).argmax(-1).item())
            return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()


class Qwen3MoeRouterStage:
    """S3: only L14 self-attention, norms and router; no FFN and no other layer."""

    def __init__(self, rank, cfg, root):
        self.config = c = AutoConfig.from_pretrained(root, local_files_only=True)
        if c.model_type != "qwen3_moe":
            raise ValueError("Qwen3Moe router stage requires a qwen3_moe checkpoint")
        self.layer = cfg["moe"]["layer"] - 1
        if not 0 <= self.layer < c.num_hidden_layers:
            raise ValueError("moe.layer outside checkpoint")
        c._attn_implementation = "eager"
        self.dtype = getattr(torch, cfg["dtype"])
        self.indices = [self.layer]
        weights = Weights(root)
        self.self_attn = Qwen3MoeAttention(c, self.layer)
        self.input_layernorm = Qwen3MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = Qwen3MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.gate = Qwen3MoeTopKRouter(c)
        prefix = f"model.layers.{self.layer}"
        weights.load(self.self_attn, prefix + ".self_attn", self.dtype)
        weights.load(self.input_layernorm, prefix + ".input_layernorm", self.dtype)
        weights.load(self.post_attention_layernorm, prefix + ".post_attention_layernorm", self.dtype)
        weights.load(self.gate, prefix + ".mlp.gate", self.dtype)
        self.rotary = Qwen3MoeRotaryEmbedding(c).to("cuda")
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
            x = torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(1, n, c.hidden_size).to("cuda")
            positions = torch.arange(pos, pos+n, device="cuda").unsqueeze(0)
            rope = self.rotary(x, positions)
            mask = None
            if n > 1:
                future = torch.arange(pos+n, device="cuda")[None, :] > positions.T
                mask = torch.zeros((n, pos+n), dtype=self.dtype, device="cuda").masked_fill_(
                    future, torch.finfo(self.dtype).min)[None, None, :, :]
            residual = x
            hidden = self.input_layernorm(x)
            hidden, _ = self.self_attn(
                hidden, position_embeddings=rope, attention_mask=mask,
                past_key_values=cache, use_cache=True)
            hidden = residual + hidden
            z = self.post_attention_layernorm(hidden)
            flat = z.reshape(-1, c.hidden_size)
            _, scores, indices = self.gate(flat)
            self.cache[rid] = (pos+n, cache)
            return hidden, z, scores, indices


class Qwen3MoeJoinStage:
    """S7: receives the combined L14 output and runs L15 onward."""

    def __init__(self, rank, cfg, root):
        self.config = c = AutoConfig.from_pretrained(root, local_files_only=True)
        if c.model_type != "qwen3_moe":
            raise ValueError("Qwen3Moe join stage requires a qwen3_moe checkpoint")
        counts = cfg["layers"]
        if min(counts) < 1 or sum(counts) != c.num_hidden_layers:
            raise ValueError("Layer partition does not match checkpoint")
        c._attn_implementation = "eager"
        self.dtype = getattr(torch, cfg["dtype"])
        self.first, self.last = rank == 1, rank == len(counts)
        start = sum(counts[:rank-1])
        self.indices = range(start, start + counts[rank-1])
        weights = Weights(root)
        self.layers = nn.ModuleList()
        for index in self.indices:
            layer = Qwen3MoeLayer(c, index)
            self.layers.append(weights.load(layer, f"model.layers.{index}", self.dtype))
        if self.first:
            embedding = nn.Embedding(c.vocab_size, c.hidden_size)
            self.embedding = weights.load(embedding, "model.embed_tokens", self.dtype)
        if self.last:
            norm = Qwen3MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self.norm = weights.load(norm, "model.norm", self.dtype)
            self.head = weights.load(head, "lm_head", self.dtype,
                                     "model.embed_tokens" if c.tie_word_embeddings else None)
        self.rotary = Qwen3MoeRotaryEmbedding(c).to("cuda")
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
            positions = torch.arange(pos, pos+n, device="cuda").unsqueeze(0)
            rope = self.rotary(x, positions)
            mask = None
            if n > 1:
                future = torch.arange(pos+n, device="cuda")[None, :] > positions.T
                mask = torch.zeros((n, pos+n), dtype=self.dtype, device="cuda").masked_fill_(
                    future, torch.finfo(self.dtype).min)[None, None, :, :]
            for layer in self.layers:
                x = layer(x, attention_mask=mask, position_ids=positions,
                          position_embeddings=rope, past_key_values=cache, use_cache=True)
            self.cache[rid] = (pos+n, cache)
            if self.last:
                return int(self.head(self.norm(x[:, -1, :])).argmax(-1).item())
            return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()


class Qwen3MoeExpertStage:
    """One FFN expert of the selected layer."""

    def __init__(self, node, cfg, root):
        self.config = c = AutoConfig.from_pretrained(root, local_files_only=True)
        if c.model_type != "qwen3_moe":
            raise ValueError("Qwen3Moe expert stage requires a qwen3_moe checkpoint")
        self.layer = cfg["moe"]["layer"] - 1
        self.expert = cfg["moe"]["experts"].index(node)
        self.dtype = getattr(torch, cfg["dtype"])
        self.indices = []
        weights = Weights(root)
        self.mlp = Qwen3MoeMLP(c, c.moe_intermediate_size)
        weights.load(self.mlp, f"model.layers.{self.layer}.mlp.experts.{self.expert}", self.dtype)
        self.cache = {}

    def expert_step(self, data, count, hidden):
        with torch.inference_mode():
            x = torch.frombuffer(bytearray(data), dtype=self.dtype).reshape(count, hidden).to("cuda")
            y = self.mlp(x)
            return y.contiguous().view(torch.uint8).cpu().numpy().tobytes()


Stage = Qwen3MoeStage
RouterStage = Qwen3MoeRouterStage
JoinStage = Qwen3MoeJoinStage
ExpertStage = Qwen3MoeExpertStage
