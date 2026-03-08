# Understanding LLM Inference: A Deep Dive into nano-vllm

This tutorial walks through how a modern LLM inference engine works, using nano-vllm (~1,200 lines of Python) as a case study. You'll learn the systems engineering behind efficient text generation: scheduling, memory management, KV-cache, CUDA graphs, and tensor parallelism.

**Prerequisites:** Familiarity with transformers, attention mechanisms, and PyTorch.

**Codebase map:**
```
nanovllm/
├── llm.py                    # User-facing API
├── config.py                 # Engine configuration
├── sampling_params.py        # Sampling configuration
├── engine/
│   ├── llm_engine.py         # Core orchestration loop
│   ├── scheduler.py          # Request scheduling
│   ├── sequence.py           # Per-request state
│   └── block_manager.py      # KV-cache memory allocator
├── models/
│   └── qwen3.py              # Qwen3 transformer implementation
├── layers/
│   ├── attention.py          # FlashAttention + Triton KV-cache kernel
│   ├── rotary_embedding.py   # RoPE positional encoding
│   ├── linear.py             # Tensor-parallel linear layers
│   ├── embed_head.py         # Embedding + LM head
│   ├── layernorm.py          # RMSNorm
│   ├── activation.py         # SiLU gating
│   └── sampler.py            # Token sampling
└── utils/
    ├── context.py            # Thread-local attention metadata
    └── loader.py             # Safetensors weight loading
```

---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [Model Architecture](#2-model-architecture)
3. [Attention & KV-Cache](#3-attention--kv-cache)
4. [Block-Based Memory Management](#4-block-based-memory-management)
5. [The Scheduler](#5-the-scheduler)
6. [Model Execution & GPU Optimization](#6-model-execution--gpu-optimization)
7. [Token Sampling](#7-token-sampling)
8. [Optimization Summary & Further Reading](#8-optimization-summary--further-reading)

---

## 1. The Big Picture

### How a `generate()` call works

Start from `example.py`:

```python
from nanovllm import LLM, SamplingParams

llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
outputs = llm.generate(prompts, sampling_params)
```

`LLM` is a thin wrapper (`llm.py`) — it inherits directly from `LLMEngine` with zero additions. Everything happens in `engine/llm_engine.py`.

### The main loop

The `generate()` method (`llm_engine.py:59-93`) runs a tight loop:

```python
def generate(self, prompts, sampling_params, use_tqdm=True):
    # 1. Tokenize and enqueue
    for prompt, sp in zip(prompts, sampling_params):
        self.add_request(prompt, sp)

    # 2. Step until all requests finish
    while not self.is_finished():
        output, num_tokens = self.step()
        # ... collect outputs, update progress bar

    # 3. Decode token IDs back to text
    outputs = [{"text": self.tokenizer.decode(token_ids), ...} for ...]
    return outputs
```

Each `step()` (`llm_engine.py:48-54`) does exactly three things:

```python
def step(self):
    seqs, is_prefill = self.scheduler.schedule()      # 1. What to run?
    token_ids = self.model_runner.call("run", seqs, is_prefill)  # 2. Run the model
    self.scheduler.postprocess(seqs, token_ids)        # 3. Update state
    return outputs, num_tokens
```

### Pipeline diagram

```
Input text
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Tokenizer (HuggingFace)                             │
│  "Hello world" → [15339, 1917]                       │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Scheduler                                           │
│  • Prefill: process new prompt tokens                │
│  • Decode: generate one new token per sequence       │
│  • Manages KV-cache block allocation                 │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Model Runner                                        │
│  • Prepares inputs (packing, slot mapping)           │
│  • Forward pass through transformer                  │
│  • CUDA graph replay for decode                      │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Sampler                                             │
│  • Temperature scaling → softmax → Gumbel-max        │
│  • Returns sampled token IDs                         │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Postprocess                                         │
│  • Append token to sequence                          │
│  • Check EOS / max_tokens → mark finished            │
│  • Deallocate KV-cache blocks                        │
└──────────────────────────────────────────────────────┘
    │
    ▼
Decoded text output
```

### Engine initialization

`LLMEngine.__init__()` (`llm_engine.py:17-34`) does four things:
1. **Spawn worker processes** for tensor parallelism (if `tensor_parallel_size > 1`)
2. **Create the ModelRunner** — loads model weights, allocates KV-cache, captures CUDA graphs
3. **Load tokenizer** from HuggingFace
4. **Create the Scheduler** with the block manager

The `is_prefill` boolean returned by `schedule()` is the key branching point for the entire engine — it determines how inputs are prepared, which attention kernel is used, and whether CUDA graphs are replayed.

---

## 2. Model Architecture

nano-vllm implements Qwen3 (`models/qwen3.py`) as a standard decoder-only transformer. The architecture is representative of most modern LLMs (LLaMA, Mistral, etc.).

### High-level structure

```python
class Qwen3ForCausalLM(nn.Module):        # Top-level wrapper
    model = Qwen3Model(config)
    lm_head = ParallelLMHead(...)

class Qwen3Model(nn.Module):              # Core transformer
    embed_tokens = VocabParallelEmbedding(...)
    layers = [Qwen3DecoderLayer(...)] * N  # N decoder layers
    norm = RMSNorm(...)                    # Final norm
```

The forward pass (`qwen3.py:172-182`):

```python
def forward(self, input_ids, positions):
    hidden_states = self.embed_tokens(input_ids)      # Token → embedding
    residual = None
    for layer in self.layers:                          # N decoder layers
        hidden_states, residual = layer(positions, hidden_states, residual)
    hidden_states, _ = self.norm(hidden_states, residual)  # Final RMSNorm
    return hidden_states
```

Note: `compute_logits()` is called separately (not inside `forward()`), which allows the LM head to extract only the last token's hidden state during prefill — avoiding wasted computation on intermediate positions.

### Decoder layer

Each `Qwen3DecoderLayer` (`qwen3.py:119-158`) follows the Pre-Norm pattern:

```
Input ──► RMSNorm ──► Self-Attention ──┐
  │                                    │
  └──────────── Residual Add ◄─────────┘
                    │
                    ▼
              ──► RMSNorm ──► MLP ──┐
                    │               │
                    └── Residual ◄──┘
```

The residual connection is fused into `RMSNorm` (`layernorm.py:28-40`): `add_rms_forward()` computes `x = x + residual` before normalizing, avoiding an extra kernel launch.

### MLP with SiLU gating

The MLP (`qwen3.py:90-116`) uses a gated architecture:

```python
class Qwen3MLP(nn.Module):
    gate_up_proj = MergedColumnParallelLinear(...)  # Projects to 2 × intermediate_size
    down_proj = RowParallelLinear(...)
    act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)   # [batch, 2 * intermediate]
        x = self.act_fn(gate_up)          # SiLU(gate) * up
        x = self.down_proj(x)
        return x
```

`SiluAndMul` (`activation.py:12-14`) splits the projection in half, applies SiLU to one half, and multiplies:

```python
def forward(self, x):
    x, y = x.chunk(2, -1)
    return F.silu(x) * y
```

The gate and up projections are merged into a single `MergedColumnParallelLinear` to reduce kernel launch overhead.

### Rotary Position Embeddings (RoPE)

RoPE (`rotary_embedding.py`) encodes position information by rotating pairs of dimensions:

```python
def apply_rotary_emb(x, cos, sin):
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin     # Rotation matrix applied
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)
```

The cos/sin values are pre-computed for all positions at init time and indexed by position during forward. The `@torch.compile` decorator on `forward()` fuses the operations into a single kernel.

### Weight loading

`Qwen3ForCausalLM.packed_modules_mapping` (`qwen3.py:186-192`) tells the loader how HuggingFace weight names map to nano-vllm's fused projections:

```python
packed_modules_mapping = {
    "q_proj": ("qkv_proj", "q"),     # q, k, v are fused into qkv_proj
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0), # gate, up are fused into gate_up_proj
    "up_proj": ("gate_up_proj", 1),
}
```

The loader (`utils/loader.py`) reads safetensors files and routes each weight shard to the correct slice of the fused parameter via `weight_loader()` callbacks.

---

## 3. Attention & KV-Cache

This is the core of efficient inference. Understanding prefill vs. decode and how the KV-cache works is essential.

### Why two phases?

**Prefill** processes all prompt tokens at once. The computation is parallel over the sequence length — it's matrix-matrix multiplication, and it's compute-bound. All K/V values are computed and stored to the cache.

**Decode** generates one token at a time. Each step takes the *last* token, computes its Q/K/V, writes K/V to cache, then attends to *all* previous K/V values from the cache. This is a matrix-vector operation — memory-bandwidth-bound.

The same model runs in both phases, but the attention computation is completely different.

### The Attention class

`layers/attention.py:43-75` handles both phases:

```python
class Attention(nn.Module):
    def forward(self, q, k, v):
        context = get_context()    # Read metadata from thread-local
        k_cache, v_cache = self.k_cache, self.v_cache

        # Write new K/V to cache (Triton kernel)
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            # Variable-length FlashAttention
            o = flash_attn_varlen_func(q, k, v, ...)
        else:
            # Decode: attend to cached K/V
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                         cache_seqlens=context.context_lens,
                                         block_table=context.block_tables, ...)
        return o
```

### The Triton KV-cache kernel

`store_kvcache_kernel` (`attention.py:10-30`) is a simple but critical Triton kernel. Each GPU thread handles one token:

```python
@triton.jit
def store_kvcache_kernel(key_ptr, key_stride, value_ptr, value_stride,
                          k_cache_ptr, v_cache_ptr, slot_mapping_ptr, D):
    idx = tl.program_id(0)                    # Token index
    slot = tl.load(slot_mapping_ptr + idx)    # Physical cache slot
    if slot == -1: return                      # Padding token, skip

    # Read K/V for this token
    key = tl.load(key_ptr + idx * key_stride + tl.arange(0, D))
    value = tl.load(value_ptr + idx * value_stride + tl.arange(0, D))

    # Write to physical cache slot
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)
```

The key insight: `slot_mapping` decouples the *logical* position in the sequence from the *physical* location in GPU memory. This is what enables block-based memory management (Section 4).

### The Context dataclass

`utils/context.py` defines a global `Context` that carries metadata from the model runner to every attention layer:

```python
@dataclass
class Context:
    is_prefill: bool = False
    cu_seqlens_q: Tensor     # Cumulative sequence lengths (query side)
    cu_seqlens_k: Tensor     # Cumulative sequence lengths (key side)
    max_seqlen_q: int        # Max query sequence length
    max_seqlen_k: int        # Max key sequence length
    slot_mapping: Tensor     # Logical → physical cache mapping
    context_lens: Tensor     # How many cached tokens each sequence has (decode)
    block_tables: Tensor     # Block table for paged attention (decode)
```

This is set by `ModelRunner.prepare_prefill()` or `prepare_decode()` and read by every `Attention.forward()` call.

### Prefix caching with FlashAttention

When prefix caching is active (`cu_seqlens_k > cu_seqlens_q`), the prefill path reads K/V directly from the cache for cached blocks, using `block_table` to locate them:

```python
if context.block_tables is not None:    # prefix cache
    k, v = k_cache, v_cache             # Read from cache instead of computed K/V
o = flash_attn_varlen_func(q, k, v, ..., block_table=context.block_tables)
```

This means if two requests share the same system prompt, the KV-cache blocks for that prompt are computed once and reused.

---

## 4. Block-Based Memory Management

### The problem

KV-cache memory is the bottleneck. Each sequence needs cache proportional to its length, and lengths vary. Naive allocation (pre-allocate max length for each sequence) wastes massive amounts of GPU memory. This is the insight from the **PagedAttention** paper: treat KV-cache like virtual memory pages.

### Block structure

`engine/block_manager.py` implements a page-based allocator. Each block stores `block_size` tokens (default 256):

```python
class Block:
    block_id: int           # Physical block index
    ref_count: int          # Number of sequences using this block
    hash: int               # Content hash for prefix caching (-1 if incomplete)
    token_ids: list[int]    # Token content (for hash matching)
```

The physical KV-cache is a single contiguous tensor allocated in `model_runner.py:112`:

```python
self.kv_cache = torch.empty(
    2,                          # K and V
    num_hidden_layers,          # One per transformer layer
    num_kvcache_blocks,         # Number of blocks
    block_size,                 # Tokens per block (256)
    num_kv_heads, head_dim      # Head dimensions
)
```

### Slot mapping

A token at logical position `i` in a sequence maps to a physical cache slot:

```
block_index = i // block_size
offset = i % block_size
block_id = sequence.block_table[block_index]
slot_id = block_id * block_size + offset
```

This indirection lets blocks be scattered in physical memory while appearing contiguous to the attention kernel.

### Allocation and deallocation

When a new sequence enters prefill, `BlockManager.allocate()` (`block_manager.py:59-82`) assigns blocks:

```python
def allocate(self, seq):
    for i in range(seq.num_blocks):
        token_ids = seq.block(i)
        h = self.compute_hash(token_ids, previous_hash)

        # Try prefix cache: does a block with this hash already exist?
        block_id = self.hash_to_block_id.get(h, -1)
        if block_id != -1 and self.blocks[block_id].token_ids == token_ids:
            # Cache hit! Reuse the block
            seq.num_cached_tokens += block_size
            block.ref_count += 1
        else:
            # Cache miss: allocate a fresh block
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)

        seq.block_table.append(block_id)
```

When a sequence finishes, `deallocate()` decrements ref counts. Blocks are freed only when `ref_count` reaches 0.

### Prefix caching via content hashing

Each completed block gets a hash computed with `xxhash`:

```python
@classmethod
def compute_hash(cls, token_ids, prefix=-1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))   # Chain with previous block's hash
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

The hash is chained — block N's hash includes block N-1's hash. This ensures that blocks are only reused when all preceding blocks also match (same prefix).

### Growing during decode

Each decode step appends one token. When a token crosses into a new block, `may_append()` (`block_manager.py:96-112`) allocates the new block. When a block is filled (token count is a multiple of `block_size`), its hash is computed and added to the cache for future reuse.

---

## 5. The Scheduler

`engine/scheduler.py` decides **what to run each step** — and it's surprisingly simple.

### Two queues

```python
class Scheduler:
    waiting: deque[Sequence]   # New sequences not yet started
    running: deque[Sequence]   # Sequences actively generating tokens
```

### Scheduling algorithm

`schedule()` (`scheduler.py:24-58`) implements a priority system — prefill always takes precedence over decode:

**Phase 1: Try prefill.** Take sequences from `waiting`, allocate KV-cache blocks, move to `running`:

```python
while self.waiting and num_seqs < self.max_num_seqs:
    seq = self.waiting[0]
    if num_batched_tokens + len(seq) > self.max_num_batched_tokens:
        break                              # Token budget exceeded
    if not self.block_manager.can_allocate(seq):
        break                              # Not enough KV-cache blocks
    self.block_manager.allocate(seq)
    seq.status = SequenceStatus.RUNNING
    self.waiting.popleft()
    self.running.append(seq)
    scheduled_seqs.append(seq)
if scheduled_seqs:
    return scheduled_seqs, True            # is_prefill = True
```

**Phase 2: Decode.** If no prefills are pending, schedule all `running` sequences for one decode step:

```python
while self.running and num_seqs < self.max_num_seqs:
    seq = self.running.popleft()
    while not self.block_manager.can_append(seq):
        if self.running:
            self.preempt(self.running.pop())  # Evict another sequence
        else:
            self.preempt(seq)                  # Evict this sequence
            break
    else:
        self.block_manager.may_append(seq)
        scheduled_seqs.append(seq)
return scheduled_seqs, False               # is_prefill = False
```

### Preemption

When KV-cache memory runs out during decode, the scheduler preempts the *last* running sequence — deallocating its blocks and moving it back to `waiting`. It will be re-prefilled later. This is a last-resort mechanism.

### Postprocessing

After the model generates a token, `postprocess()` (`scheduler.py:65-71`) updates each sequence:

```python
def postprocess(self, seqs, token_ids):
    for seq, token_id in zip(seqs, token_ids):
        seq.append_token(token_id)
        if (not seq.ignore_eos and token_id == self.eos) \
                or seq.num_completion_tokens == seq.max_tokens:
            seq.status = SequenceStatus.FINISHED
            self.block_manager.deallocate(seq)
            self.running.remove(seq)
```

---

## 6. Model Execution & GPU Optimization

`engine/model_runner.py` is where the rubber meets the road — it bridges the scheduling layer and the model.

### Input preparation: Prefill

`prepare_prefill()` (`model_runner.py:126-162`) packs multiple variable-length sequences into a single batch with **no padding**:

```python
def prepare_prefill(self, seqs):
    input_ids = []
    positions = []
    cu_seqlens_q = [0]        # Cumulative sequence lengths
    slot_mapping = []

    for seq in seqs:
        input_ids.extend(seq[seq.num_cached_tokens:])   # Skip cached prefix
        positions.extend(range(seq.num_cached_tokens, len(seq)))
        cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)

        # Map each token position to its physical KV-cache slot
        for block_idx in range(seq.num_cached_blocks, seq.num_blocks):
            start = seq.block_table[block_idx] * self.block_size
            slot_mapping.extend(range(start, end))

    set_context(True, cu_seqlens_q, cu_seqlens_k, ...)
    return input_ids, positions
```

The `cu_seqlens` (cumulative sequence lengths) format tells FlashAttention where each sequence starts and ends within the packed tensor. This avoids wasting compute on padding tokens.

### Input preparation: Decode

`prepare_decode()` (`model_runner.py:164-180`) is simpler — only one token per sequence:

```python
def prepare_decode(self, seqs):
    for seq in seqs:
        input_ids.append(seq.last_token)          # Only the last token
        positions.append(len(seq) - 1)             # Its position
        context_lens.append(len(seq))              # How many cached K/V to attend to
        slot_mapping.append(                       # Where to write new K/V
            seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        )
    block_tables = self.prepare_block_tables(seqs) # For paged attention lookup
    set_context(False, slot_mapping=..., context_lens=..., block_tables=...)
```

### CUDA graph capture

CUDA graphs record a sequence of GPU operations and replay them without CPU-side overhead. This is critical for decode, where the computation per step is tiny but launch overhead is significant.

`capture_cudagraph()` (`model_runner.py:216-251`) pre-captures graphs for common batch sizes:

```python
def capture_cudagraph(self):
    self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
    self.graphs = {}

    for bs in reversed(self.graph_bs):
        graph = torch.cuda.CUDAGraph()
        # Warmup run
        outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
        # Capture
        with torch.cuda.graph(graph, self.graph_pool):
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
        self.graphs[bs] = graph
```

During decode, `run_model()` (`model_runner.py:189-206`) finds the smallest captured graph that fits the current batch size, copies inputs into the pre-allocated buffers, and replays:

```python
def run_model(self, input_ids, positions, is_prefill):
    if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
        return self.model.compute_logits(self.model(input_ids, positions))
    else:
        bs = input_ids.size(0)
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        # Copy inputs into graph's pre-allocated buffers
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)      # -1 = padding (Triton kernel skips)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph.replay()                             # Zero CPU overhead
        return self.model.compute_logits(graph_vars["outputs"][:bs])
```

### KV-cache sizing

`allocate_kv_cache()` (`model_runner.py:100-118`) profiles GPU memory usage after loading the model, then allocates all remaining memory (up to `gpu_memory_utilization`, default 90%) to KV-cache blocks:

```python
def allocate_kv_cache(self):
    free, total = torch.cuda.mem_get_info()
    used = total - free
    peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
    current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
    block_bytes = 2 * num_layers * block_size * num_kv_heads * head_dim * dtype_size
    config.num_kvcache_blocks = int(total * 0.9 - used - peak + current) // block_bytes
```

The KV-cache is then assigned to each attention layer:

```python
for module in self.model.modules():
    if hasattr(module, "k_cache"):
        module.k_cache = self.kv_cache[0, layer_id]   # Shape: [num_blocks, block_size, num_kv_heads, head_dim]
        module.v_cache = self.kv_cache[1, layer_id]
```

### Tensor parallelism

Multi-GPU support is baked into the linear layers (`layers/linear.py`):

- **`ColumnParallelLinear`**: Output dimension is sharded. Each GPU computes `output_size / tp_size` outputs. No communication needed after the forward pass.
- **`RowParallelLinear`**: Input dimension is sharded. Each GPU computes a partial sum, then an `all_reduce` combines results across GPUs.
- **`QKVParallelLinear`**: Specialized for attention — shards Q heads and KV heads independently across GPUs.

Worker coordination (`model_runner.py:41-89`) uses shared memory: rank 0 pickles method calls into a `SharedMemory` buffer, sets events, and workers unpickle and execute.

---

## 7. Token Sampling

`layers/sampler.py` is just 6 lines of logic, but it's worth understanding.

```python
class Sampler(nn.Module):
    @torch.compile
    def forward(self, logits, temperatures):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))  # Temperature scaling
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)
        return sample_tokens
```

### The Gumbel-max trick

Instead of using `torch.multinomial` (which is slow on GPU), nano-vllm uses the **Gumbel-max trick**:

1. Compute probabilities: `p = softmax(logits / temperature)`
2. Draw Gumbel noise: `g = -log(-log(U))` where `U ~ Uniform(0,1)`, equivalent to `Exponential(1)`
3. Select: `argmax(p / exponential_noise)` = `argmax(log(p) + gumbel_noise)`

This produces exact samples from the categorical distribution but uses `argmax` instead of `multinomial` — which is much faster on GPU.

### Why no greedy decoding?

`sampling_params.py` enforces `temperature > 1e-10`:

```python
def __post_init__(self):
    assert self.temperature > 1e-10, "greedy sampling is not permitted"
```

Greedy decoding (`argmax` without noise) would require a separate code path. Since temperature can be set arbitrarily close to 0 (e.g., `0.001`) to approximate greedy behavior, there's no need for a special case.

---

## 8. Optimization Summary & Further Reading

### Optimization inventory

| Optimization | Where | Impact |
|---|---|---|
| **FlashAttention** | `attention.py` | Memory-efficient attention, O(1) extra memory instead of O(n²) |
| **CUDA Graphs** | `model_runner.py:216-251` | Eliminates CPU launch overhead for decode (~30% speedup) |
| **torch.compile** | `sampler.py`, `layernorm.py`, `activation.py`, `rotary_embedding.py` | Fuses Python-level ops into efficient GPU kernels |
| **Triton kernel** | `attention.py:10-30` | Custom KV-cache write kernel, avoids copying |
| **Prefix caching** | `block_manager.py` | Reuses KV-cache blocks for shared prefixes |
| **Block-based KV-cache** | `block_manager.py` | Eliminates memory fragmentation (PagedAttention) |
| **Variable-length packing** | `model_runner.py:126-162` | No padding waste in prefill batches |
| **Fused projections** | `qwen3.py:186-192` | QKV and gate/up merged into single matmuls |
| **Fused residual + norm** | `layernorm.py:28-40` | One kernel instead of two |
| **Tensor parallelism** | `linear.py`, `embed_head.py` | Multi-GPU scaling via weight sharding |

### Benchmark results

From `bench.py` with 256 sequences on RTX 4070 Laptop (8GB), Qwen3-0.6B:

| Engine | Output Tokens | Time (s) | Throughput (tok/s) |
|--------|--------------|----------|--------------------|
| vLLM | 133,966 | 98.37 | 1,362 |
| nano-vllm | 133,966 | 93.41 | 1,434 |

~1,200 lines of Python matching (and slightly exceeding) the performance of vLLM's 150k+ line codebase.

### Further reading

- **PagedAttention / vLLM paper**: *Efficient Memory Management for Large Language Model Serving with PagedAttention* (Kwon et al., 2023) — the block-based KV-cache idea
- **FlashAttention**: *FlashAttention: Fast and Memory-Efficient Exact Attention* (Dao et al., 2022) — the IO-aware attention algorithm
- **FlashAttention-2**: *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (Dao, 2023)
- **Continuous batching**: *Orca: A Distributed Serving System for Transformer-Based Generative Models* (Yu et al., 2022) — iteration-level scheduling
- **CUDA Graphs**: NVIDIA documentation on CUDA graph capture and replay
- **Gumbel-max trick**: *Categorical Reparameterization with Gumbel-Softmax* (Jang et al., 2017)
