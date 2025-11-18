import torch
from torch import Tensor
import torch.nn as nn
import math
import einops
from jaxtyping import Float,Int

from .utils import scaled_dot_product_attention


class Embedding(nn.Module):
    def __init__(
            self,
            num_embeddings:int,
            embedding_dim:int,
            device:torch.device|None = None,
            dtype:torch.dtype|None=None
            ):
        super().__init__()

        factor_kwargs = {'device':device,'dtype':dtype}
        embed = torch.empty((num_embeddings,embedding_dim),**factor_kwargs)
        std = math.sqrt(2/(num_embeddings+embedding_dim))
        nn.init.trunc_normal_(embed,mean=0,std=std,a=-3*std,b=3*std)
        self.weight = nn.Parameter(embed)



    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.weight[x]
    


class RMSNorm(nn.Module):
    def __init__(
            self,
            d_model:int,
            epsilon:float=1e-5,
            device:torch.device|None = None,
            dtype:torch.dtype|None = None):
        super().__init__()
        factory_kwargs = {'device':device,'dtype':dtype}
        g = torch.ones((d_model,),**factory_kwargs)
        self.weight = nn.Parameter(g)
        self.epsilon = epsilon



    def forward(self,x:torch.Tensor)->torch.Tensor:
        '''
        Args:
          x:float[N,T,d_model]
        '''
        in_dtype = x.dtype
        x = x.to(torch.float32)

        squared_x = torch.square(x)
        mean_squared = einops.reduce(squared_x,'... d_model -> ...','mean')
    
        rms = torch.sqrt(mean_squared+self.epsilon)

        x = x/rms.unsqueeze(-1)*self.weight
        x = x.to(in_dtype)
        return x






class Linear(nn.Module):
    def __init__(
            self,
            in_features:int,
            out_features:int,
            device:torch.device|None=None,
            dtype:torch.dtype|None=None):
        super().__init__()
        
        factory_kwargs = {'device':device,'dtype':dtype}

        std =math.sqrt(2/(in_features+out_features))
        W = torch.empty((out_features,in_features),**factory_kwargs)
        nn.init.trunc_normal_(W,mean=0,std=std,a=-3*std,b=3*std)
        self.weight = nn.Parameter(W)



    def forward(self,x:torch.Tensor)->torch.Tensor:
        out = einops.einsum(x,self.weight,'... d_in,d_out d_in -> ... d_out')
        return out
    


class SwiGLU(nn.Module):
    def __init__(
            self,
            d_model:int,
            d_ff:int,
            device:torch.device|None =None,
            dtype:torch.dtype|None =None
              ):
        super().__init__()

        self.w1 = Linear(d_model,d_ff,device,dtype)
        self.w3 = Linear(d_model,d_ff,device,dtype)
        self.w2 = Linear(d_ff,d_model,device,dtype)


    def forward(self,x:torch.Tensor)->torch.Tensor:
        x1 = einops.einsum(x,self.w1.weight,'... d_model,d_ff d_model -> ... d_ff')
        x2 = einops.einsum(x,self.w3.weight,'... d_model,d_ff d_model -> ... d_ff')

        # Do SiLU
        x1 = x1*torch.sigmoid(x1)
        out = x1*x2
        out = einops.einsum(out,self.w2.weight,'... d_ff,d_model d_ff -> ... d_model')
        return out
    


class RoPE(nn.Module):
    def __init__(
            self,
            d_k:int,
            theta:float=10_000,
            max_seq_len:int=1_000,
            device:torch.device|None = None,
            dtype:torch.dtype|None = None
            ):
        super().__init__()

        factory_kwargs = {'device':device,'dtype':dtype}
        rotation_table = torch.empty((max_seq_len,d_k,2),**factory_kwargs)
        for i in range(max_seq_len):
            for k in range(1,d_k//2+1):
                theta_i_k = i/(theta**((2*k-2)/d_k))
                cos = math.cos(theta_i_k)
                sin = math.sin(theta_i_k)
                rotation_table[i,2*k-2,0] = cos
                rotation_table[i,2*k-2,1] = -1*sin
                rotation_table[i,2*k-1,0] = sin
                rotation_table[i,2*k-1,1] = cos


        self.register_buffer('rotation',rotation_table,persistent=False)


    def forward(
            self,
            query_or_key:Float[Tensor,'... seq_len d_k'],
            positions:Int[Tensor,'... seq_len'],
            ):
        query_or_key = einops.rearrange(query_or_key,'... seq_len (d_k_half two) -> ... seq_len d_k_half two',two=2)
        query_or_key = torch.repeat_interleave(query_or_key,repeats=2,dim=-2) # now shape is '... seq_len dk 2'

        seleced_rotations = self.rotation[positions] # '... seq_len dk 2'
        query_or_key_rotated = query_or_key*seleced_rotations

        query_or_key_rotated = einops.reduce(query_or_key_rotated,'... seq_len d_k two -> ... seq_len d_k','sum')
        return query_or_key_rotated
    


class MultiHeadSelfAttention(nn.Module):
    rope:RoPE|None = None
    def __init__(
            self,
            d_model:int,
            num_heads:int,
            theta:float = 10_000,
            max_seq_len:int = 1_000,
            device:torch.device|None = None,
            dtype:torch.dtype|None = None):
        super().__init__()
        assert d_model%num_heads ==0,f'd_model must be divisiable by num_heads,{d_model},{num_heads}'
        d_k = d_model//num_heads

        cls = type(self)
        if cls.rope is None:
            cls.rope = RoPE(d_k,theta=theta,max_seq_len=max_seq_len,device=device,dtype=dtype)

        self.rope = cls.rope
    
        self.q_proj = Linear(d_model,d_model,device,dtype)
        self.k_proj = Linear(d_model,d_model,device,dtype)
        self.v_proj = Linear(d_model,d_model,device,dtype)

        self.output_proj = Linear(d_model,d_model,device,dtype)

        self.num_heads = num_heads
        self.head_dim = d_k


    def forward(
            self,
            input:Float[Tensor,'... len d_model'],
            token_positions:Int[Tensor,'... len']|None =None,
            )->Float[Tensor,'... len d_model']:
        Q = einops.einsum(input,self.q_proj.weight,'... len1 d_in,d_model d_in -> ... len1 d_model')
        K = einops.einsum(input,self.k_proj.weight,'... len2 d_in,d_model d_in -> ... len2 d_model')
        V = einops.einsum(input,self.v_proj.weight,'... len2 d_in,d_model d_in -> ... len2 d_model')

        Q = einops.rearrange(Q,'... len1 (num_heads head_dim) -> ...  num_heads len1 head_dim',num_heads = self.num_heads)
        K = einops.rearrange(K,'... len2 (num_heads head_dim) -> ...  num_heads len2 head_dim',num_heads = self.num_heads)
        V = einops.rearrange(V,'... len2 (num_heads head_dim) -> ...  num_heads len2 head_dim',num_heads = self.num_heads)


        seq_len = Q.shape[-2]
        if token_positions is not None:
          # token_positions = torch.arange(seq_len,device=Q.device,dtype=torch.int32)
          Q = self.rope(Q,token_positions)
          K = self.rope(K,token_positions)
       
        mask = torch.ones((seq_len,seq_len),dtype=torch.int32,device = Q.device)
        mask = torch.tril(mask) ==1

        out = scaled_dot_product_attention(Q,K,V,mask)
        out = einops.rearrange(out,'... num_heads len head_dim -> ... len (num_heads head_dim)')
        out = einops.einsum(out,self.output_proj.weight,'... len d_model, d_out d_model -> ... len d_out')
        return out
    


class TransformerBlock(nn.Module):
    def __init__(
            self,
            d_model:int,
            num_heads:int,
            d_ff:int,
            theata:float =10_000,
            max_seq_len:int =1_000,
            device:torch.device|None = None,
            dtype:torch.dtype|None=None):
        super().__init__()

        self.ln1 = RMSNorm(d_model,device=device,dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model,num_heads,theta=theata,max_seq_len=max_seq_len, device=device,dtype=dtype)
        self.ln2 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ffn = SwiGLU(d_model,d_ff,device=device,dtype=dtype)



    def forward(
            self,
            input:Float[Tensor,'... seq_len d_model']
            )->Float[Tensor,'... seq_len d_model']:
        seq_len = input.shape[-2]
        out1 = self.ln1(input)
        positions = torch.arange(seq_len,device=input.device,dtype=torch.int32).unsqueeze(0)
        out1 = self.attn(out1,positions)
        out1 = input+out1

        out2 = self.ln2(out1)
        out2 = self.ffn(out2)
        out2 = out1+out2
        return out2























    






        


        