import einops
from jaxtyping import Float,Int
import math
import torch
from torch import Tensor
import torch.nn as nn

from .transformer_layers import Embedding,TransformerBlock,RMSNorm,Linear


class Transformer(nn.Module):
    def __init__(
            self,
            vocab_size:int,
            context_len:int,
            d_model:int,
            num_layers:int,
            num_heads:int,
            d_ff:int,
            rope_theta,
            device:torch.device|None=None,
            dtype:torch.dtype|None = None,
            ):
        super().__init__()

        self.token_embeddings = Embedding(vocab_size,d_model,device,dtype)
        self.layers = nn.Sequential(*[TransformerBlock(d_model,num_heads,d_ff,rope_theta,context_len,device,dtype) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model,device=device,dtype=dtype)
        self.lm_head = Linear(d_model,vocab_size,device,dtype)



    def forward(self,x:Int[Tensor,'batch_size seq_len'])->Float[Tensor,'batch_size seq_len vocab_size']:
        input = self.token_embeddings(x)
        out = self.layers(input)
        out = self.ln_final(out)
        out = self.lm_head(out)
        return out


        