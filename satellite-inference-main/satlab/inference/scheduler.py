import asyncio
import json
import uuid
from collections import deque
from pathlib import Path
from time import monotonic_ns as now
from transformers import AutoTokenizer
from satlab.observability.metrics import latency


def encode_user_prompt(tokenizer, prompt):
    """Format a user prompt with chat_template if available, falling back to ChatML or raw encoding."""
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return tokenizer.encode(text, add_special_tokens=False)
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<|im_start|>" in vocab and "<|im_end|>" in vocab:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        return tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.encode(prompt, add_special_tokens=True)


class Scheduler:
    def __init__(self, cfg, stage, process, send, log, on_release=None):
        self.cfg = cfg
        self.stage = stage
        self.process = process
        self.send = send
        self.log = log
        self.on_release = on_release
        root = Path(cfg["container_model_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        generation_config = root / "generation_config.json"
        gen = json.loads(generation_config.read_text()) if generation_config.exists() else {}
        eos = gen.get("eos_token_id", self.tokenizer.eos_token_id)
        self.eos = set(eos if isinstance(eos,list) else [eos])
        self.active = {}
        self.pending = deque()

    async def reply_token(self, h):
        rid, token = h["id"], h["token"]
        r = self.active[rid]
        stamp = now()
        self.log("token", id=rid, token_index=len(r["ids"]), received_ns=stamp)
        r["times"].append(stamp)
        r["ids"].append(token)
        if token not in self.eos and len(r["ids"]) < r["limit"]:
            pos = len(r["prompt_ids"]) + len(r["ids"])-1
            await self.process(dict(kind="step",id=rid,pos=pos,n=1),[token])
            return
        if self.on_release is not None:
            await self.on_release(rid)
        else:
            self.stage.cache.pop(rid, None)
            await self.send(dict(kind="release",id=rid))
        # All downstream frames are FIFO. Release precedes a new prefill.
        del self.active[rid]
        times = r["times"]
        result_row = dict(request_id=rid, prompt=r["prompt"],
            text=self.tokenizer.decode(r["ids"],skip_special_tokens=True), token_ids=r["ids"],
            prompt_tokens=len(r["prompt_ids"]), finish_reason="eos" if token in self.eos else "length",
            accepted_ns=r["accepted"], admitted_ns=r["admitted"], token_ns=times,
            **latency(r['accepted'], r['admitted'], times))
        if r.get("meta"):
            for k, v in r["meta"].items():
                if k not in result_row:
                    result_row[k] = v
        r["future"].set_result(result_row)
        await self.admit()

    async def admit(self):
        while self.pending and len(self.active) < self.cfg["max_active"]:
            r = self.pending.popleft()
            rid = r["id"]
            self.active[rid] = r
            r["admitted"] = now()
            await self.process(dict(kind="step",id=rid,pos=0,n=len(r["prompt_ids"])),r["prompt_ids"])

    async def submit(self, rd, wr):
        try:
            msg = json.loads(await rd.readline())
            accepted = now()
            prompts, limit = msg["prompts"], msg["max_new_tokens"]
            meta_list = msg.get("meta")
            if meta_list is not None and (not isinstance(meta_list, list) or len(meta_list) != len(prompts)):
                raise ValueError("meta must match prompts length")
            if not isinstance(prompts,list) or not prompts or len(prompts)+len(self.active)+len(self.pending)>self.cfg["max_pending"]+self.cfg["max_active"]:
                raise ValueError("queue full or empty submission")
            if not isinstance(limit,int) or not 1<=limit<self.cfg["max_context"]:
                raise ValueError("invalid generation limit")
            rows = []
            for idx, prompt in enumerate(prompts):
                if not isinstance(prompt,str) or not prompt.strip():
                    raise ValueError("empty prompt")
                tokens = encode_user_prompt(self.tokenizer, prompt)
                if len(tokens)+limit>min(self.cfg["max_context"],self.stage.config.max_position_embeddings):
                    raise ValueError("context budget exceeded")
                row_meta = meta_list[idx] if (meta_list and isinstance(meta_list[idx], dict)) else None
                rows.append(dict(id=uuid.uuid4().hex, accepted=accepted, prompt=prompt, prompt_ids=tokens, ids=[], times=[], limit=limit,
                                 meta=row_meta, future=asyncio.get_running_loop().create_future()))
            self.pending.extend(rows)
            await self.admit()
            result = {"results":await asyncio.gather(*(r["future"] for r in rows))}
        except (ValueError,KeyError,TypeError) as exc:
            result = {"error":str(exc)}
        try:
            wr.write((json.dumps(result,ensure_ascii=False)+"\n").encode())
            await wr.drain()
        finally:
            wr.close()
