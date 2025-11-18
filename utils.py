import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
import torch.nn as nn
from jaxtyping import Bool,Float,Int
import einops
import math

from collections.abc import Iterable


def softmax(input:torch.Tensor,dim:int)->torch.Tensor:
    input = input - torch.max(input,dim=dim,keepdim=True)[0]
    exp = torch.exp(input)
    prob = exp/torch.sum(exp,dim=dim,keepdim=True)
    return prob



def scaled_dot_product_attention(Q:Float[Tensor,'batch_size ... len1 d_k'],
                                 K:Float[Tensor,'batch_size ... len2 d_k'],
                                 V:Float[Tensor,'batch_size ... len2 d_v'],
                                 mask:Bool[Tensor,'len1 len2']|None = None
                                 ):
    scores = einops.einsum(Q,K,'batches ... len1 d_k,batches ... len2 d_k -> batches ... len1 len2')
    scores/=math.sqrt(Q.shape[-1])

    if mask is not None:
        mask = ~mask
        scores = torch.masked_fill(scores,mask,-100)

    probs = softmax(scores,dim=-1)
    result = einops.einsum(probs,V,'batch ... len1 len2 , batch ... len2 d_v -> batch ... len1 d_v')
    return result



def cross_entropy(
        x:Float[Tensor,'... vocab_size'],
        target:Int[Tensor,'...']
        )->Float[Tensor,'']:
    x = x.view(-1,x.shape[-1])
    target = target.view(-1)
    max = torch.max(x,dim=-1,keepdim=True)[0]
    x = x - max
    batch_size = x.shape[0]
    target_logits = x[torch.arange(batch_size).reshape((batch_size,)),target]
    exp_sum = torch.exp(x)
    exp_sum = einops.reduce(exp_sum,'batch_size vocab_size -> batch_size','sum')
    exp_sum = torch.log(exp_sum)
    loss = -torch.sum(target_logits-exp_sum)/batch_size
    return loss



def get_lr_cosine_schedule(it:int,max_lr_rate:float,min_lr_rate:float,warm_up_iters:int,cosine_cycle_iters:int)->float:
    if it < warm_up_iters:
        return (it/warm_up_iters)*max_lr_rate
    
    if it > cosine_cycle_iters:
        return min_lr_rate
    
    return min_lr_rate + 0.5*(1+math.cos((it-warm_up_iters)/(cosine_cycle_iters-warm_up_iters)*math.pi))*(max_lr_rate-min_lr_rate)

   
def gradient_clipping(params:Iterable[nn.Parameter],max_l2norm:float)->None:
   grads = [p.grad for p in params if p.grad is not None]
   if not grads:
       return
   
   total_norm = torch.norm(torch.stack([torch.norm(g.detach(),2) for g in grads]),2)
   coffe = max_l2norm/(total_norm+1e-6)
   if coffe<1:
       for g in grads:
           g.detach().mul_(coffe)


def get_a_batch_from_long_sequence(dataset:npt.NDArray,batch_size:int,context_len:int,device:str)->tuple[Tensor,Tensor]:
    '''
    Args:
     dataset : numpy 1D array
    Returns:
      both items of the tuple is : Float[Tensor,'batche_size context_len']
      item1 :sampled input sequences
      item2: language modeling labels
    '''
    total_len = dataset.shape[0]
    start = np.random.randint(0,total_len-context_len,size=(batch_size,))
    start_indices = start[:,None]+np.arange(context_len)
    next_indices = start[:,None]+np.arange(1,context_len+1)

    input = dataset[start_indices]
    next = dataset[next_indices]

    a,b= torch.from_numpy(input).to(dtype=torch.long).to(device=device),torch.from_numpy(next).to(dtype=torch.long).to(device=device)
    return a,b



def save_checkpoint(model:nn.Module,optimizer:torch.optim.Optimizer,iteration:int,out_path):
    state_dict = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'iteration':iteration}
    torch.save(state_dict,out_path)



def load_checkpoint(src,model:nn.Module,optimzer:torch.optim.Optimizer)->int:
    state_dict = torch.load(src)
    model.load_state_dict(state_dict['model'])
    optimzer.load_state_dict(state_dict['optimizer'])
    iteration = state_dict['iteration']
    return iteration








    
