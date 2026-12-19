
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 65          # overwritten from data/meta.pkl at train time
    block_size: int = 256         # context length
    n_layer: int = 4            
    n_embd: int = 384             # width
    n_head: int = 4             # query heads
    n_kv_head: int = 4            # key/value heads (< n_head => GQA, 1 => MQA)
    ffn_multiple_of: int = 64     # SwiGLU hidden dim rounded up to this
    ffn_dim_multiplier: float = 1.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.1
    norm_type: str = "prenorm"    # "prenorm" | "postnorm"
    tie_weights: bool = True


@dataclass
class TrainConfig:
    data_dir: str = "data"
    out_dir: str = "out"
    seed: int = 1337
    device: str = "auto"          
    dtype: str = "auto"           
    compile: bool = False         

    batch_size: int = 32
    grad_accum_steps: int = 1
    max_iters: int = 2000
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0

    eval_interval: int = 250
    eval_iters: int = 100
    log_interval: int = 10
    sample_tokens: int = 300      # tokens sampled at each eval (0 = off)

    wandb: bool = False           # log to Weights & Biases
    wandb_project: str = "nanogpt"
    wandb_run_name: str = ""      # "" = auto-generated
    stats_interval: int = 100     # log q/k norms, attn entropy, FFN activations every N iters
    attn_map_interval: int = 500  # log attention heatmaps every N iters (0 = off)
