import torch
from satlab.models.loader import Weights
from transformers import AutoConfig, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

class QwenStage:
    def __init__(self, rank, cfg, root):
        self.config = c = AutoConfig.from_pretrained(root, local_files_only=True)
        if c.model_type != "qwen3" or getattr(c, "use_sliding_window", False):
            raise ValueError("Select a dense Qwen3 checkpoint with full attention or add an adapter")
        counts = cfg["layers"]
        if min(counts) < 1 or sum(counts) != c.num_hidden_layers:
            raise ValueError("Layer partition does not match checkpoint")
        c._attn_implementation = "eager"
        self.dtype = getattr(torch, cfg["dtype"])
        self.first, self.last = rank == 1, rank == len(counts)
        start = sum(counts[:rank-1])
        self.indices = range(start, start + counts[rank-1])
        weights = Weights(root)
        self.layers = []
        for i in self.indices:
            with torch.device("meta"):
                layer = Qwen3DecoderLayer(c, i)
            self.layers.append(weights.load(layer, f"model.layers.{i}", self.dtype))
        if self.first:
            with torch.device("meta"):
                embedding = torch.nn.Embedding(c.vocab_size, c.hidden_size)
            self.embedding = weights.load(embedding, "model.embed_tokens", self.dtype)
        if self.last:
            with torch.device("meta"):
                norm = Qwen3RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
                head = torch.nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self.norm = weights.load(norm, "model.norm", self.dtype)
            self.head = weights.load(head, "lm_head", self.dtype, "model.embed_tokens" if c.tie_word_embeddings else None)
        self.rotary = Qwen3RotaryEmbedding(c).to("cuda")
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
                mask = torch.zeros((n,pos+n), dtype=self.dtype, device="cuda").masked_fill_(future, torch.finfo(self.dtype).min)[None,None,:,:]
            for layer in self.layers:
                x = layer(x, attention_mask=mask, position_ids=positions, position_embeddings=rope, past_key_values=cache, use_cache=True)
            self.cache[rid] = (pos+n, cache)
            if self.last:
                return int(self.head(self.norm(x[:,-1,:])).argmax(-1).item())
            return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
