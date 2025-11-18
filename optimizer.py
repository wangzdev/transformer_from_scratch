import torch
import torch.nn as nn
import torch.optim as optim

from collections.abc import Callable
import math
from typing import Optional


class SGD(optim.Optimizer):
    def __init__(self,params,lr=1e-4):
        if lr<0:
            raise ValueError('learning rate can not be negative:{lr}!')

        default = {'lr':lr}
        super().__init__(params,default)



    def step(self,closure:Optional[Callable]=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue
                print(f'type p is :{type(p)}')
                state = self.state[p]
                t = state.get('t',0)
                p.data += -lr/math.sqrt(t+1)*p.grad.data
                state['t'] = t+1

        return loss
    


class AdamW(optim.Optimizer):
    def __init__(
            self,
            params,
            lr=1e-4,
            weight_decay=0.01,
            betas = (0.9,0.999),
            eps=1e-8
            ):
        if lr <0:
            raise ValueError(f'lr less than 0 :{lr}')
        
        defaults = {'lr':lr}
        super().__init__(params,defaults)

        self._weight_decay = weight_decay
        self._betas = betas
        self._eps = eps


    def step(self,closure:Optional[Callable]=None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group['lr']
            for param in group['params']:
                if param.grad is None:
                    continue
                state = self.state[param]
                m = state.get('m',torch.zeros_like(param.grad,device=param.device))
                v = state.get('v',torch.zeros_like(param.grad,device=param.device))
                t = state.get('t',1)
                beta1,beta2 = self._betas
                m = beta1*m+(1-beta1)*param.grad
                v = beta2*v +(1-beta2)*torch.square(param.grad)

                lr_t = lr*math.sqrt(1-beta2**t)/(1-beta1**t)
                param.data+= -lr_t*m/torch.sqrt(v+self._eps)
                param.data+= -lr*self._weight_decay*param.data

                # update
                state['m'] = m
                state['v'] =v
                state['t'] =t+1

        return loss










