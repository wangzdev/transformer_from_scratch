import logging
import os
from .transformer import Transformer
from .optimizer import AdamW
from .utils import get_a_batch_from_long_sequence,cross_entropy,get_lr_cosine_schedule,softmax

from jaxtyping import Int
import numpy as np
from torch import Tensor as Tensor
import math
import torch
import torch.nn as nn
import wandb


def find_lr(
        model_cls,
        optimizer_cls,
        model_args:dict,
        start_lr=1e-7,
        end_lr =1e-1,
        batch_size=6,
        context_len=256,
        device='mps',
        num_iters=200,
        train_dataset_path = 'data/tiny_stories_train.bpe'
        ):
    model = model_cls(**model_args).to(device)
    optimizer = optimizer_cls(model.parameters(),lr=start_lr)
    train_dataset = np.memmap(train_dataset_path,dtype=np.int64,mode='r')

    lr_mutiplier = (end_lr/start_lr)**(1.0/num_iters)

    losses =[]
    lrs = []
    current_lr = start_lr
    for t in range(num_iters):
        model.train()
        for g in optimizer.param_groups:
            g['lr'] = current_lr
        
        optimizer.zero_grad()

        input,gt = get_a_batch_from_long_sequence(train_dataset,batch_size,context_len,device)
        logits = model(input)
        loss = cross_entropy(logits,gt)

        loss.backward()
        optimizer.step()

        losses.append(loss.cpu().item())
        lrs.append(current_lr)
        current_lr = current_lr*lr_mutiplier

        if t%20==0:
            print(f'lr:{lrs[-1]},loss:{losses[-1]}')


    return losses,lrs
       
        



def setup_logger(log_file:str,log_data:str):
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)

    data_logger = logging.getLogger('data_log')
    data_logger.setLevel(logging.INFO)

    if not logger.handlers:
        file_handler = logging.FileHandler(log_file,mode='a')
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s -%(message)s')
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        streaming_handler = logging.StreamHandler()
        streaming_handler.setFormatter(file_formatter)
        logger.addHandler(streaming_handler)

    if not data_logger.handlers:
        file_handler = logging.FileHandler(log_data)
        formatter = logging.Formatter('%(message)s')
        file_handler.setFormatter(formatter)
        data_logger.addHandler(file_handler)

        if os.path.getsize(log_data) ==0:
            data_logger.info('step,train_loss,val_loss,curr_r')

    return logger,data_logger




def evaluate(model:nn.Module,val_dataset,batch_size,context_len,device)->tuple[float,float]:
    '''
    Returns:
     1st item of tuple: eval loss
     2nd item of tuple: perplexity
    '''
    model.eval()
    num_batches =50
    total_loss =0.0

    for _ in range(num_batches):
        input,gt = get_a_batch_from_long_sequence(val_dataset,batch_size,context_len,device)
        with torch.no_grad():
            logits = model(input)
            loss = cross_entropy(logits,gt)
            total_loss+= loss.cpu().item()

    average_loss = total_loss/num_batches
    perplexity = math.exp(average_loss)
    return average_loss,perplexity





def train(
        model,
        optimizer,
        train_dataset_path:str,
        val_dataset_path:str,
        max_lr:float=3e-4,
        min_lr:float =3e-5,
        num_epoches:int =10,
        device:str = 'mps',
        print_every:int =100,
        save_every:int = 1000,
        batch_size:int = 32,
        context_len:int =1024,
        checkpoint_save_dir:str = 'checkpoints',
        log_file:str = 'training_run.log',
        data_log:str = "training_data.csv",
        use_wandb:bool = True,
        wandb_proj_name ='mini_nano_gpt',
        wandb_run_name = 'first_run',
        max_run_steps:int|None =None
        ):
    '''
    Args:
     train_dataset_path: the path contains binary file of the tokenized text
     val_dataset_path: same as train_dataset_path
    '''
    logger,data_logger = setup_logger(log_file,data_log)
    os.makedirs(checkpoint_save_dir,exist_ok=True)
   

    train_dataset = np.memmap(train_dataset_path,dtype=np.int64,mode='r')
    val_dataset = np.memmap(val_dataset_path,dtype=np.int64,mode='r')

    total_tokens = len(train_dataset)
    tokens_per_batch = batch_size*context_len
    steps_per_epoch = total_tokens//tokens_per_batch
    total_steps = num_epoches*steps_per_epoch
    if max_run_steps is not None:
        if max_run_steps<total_steps:
            total_steps = max_run_steps
            
    logger.info(f'total tokens:{total_tokens},tokens_per_batch:{tokens_per_batch},steps_per_epoch:{steps_per_epoch},total_steps:{total_steps},number_epoches:{num_epoches}')
    
    warmup_iters = int(total_steps*0.05)
    
    best_val_loss = 10_000
  

    if use_wandb:
        config = {'min_lr':min_lr,'max_lr':max_lr,'batch_size':batch_size,'epoches':num_epoches,'context_len':context_len,'device':device}
        wandb.init(project=wandb_proj_name,name=wandb_run_name,config=config)
        wandb.watch(model,log='all',log_freq=print_every)

    
    start_step =0
    if os.path.exists(os.path.join(checkpoint_save_dir,'latest.pt')):
        states = torch.load(os.path.join(checkpoint_save_dir,'latest.pt'))
        model_params = states['model']
        optimizer_params = states['optimizer']
        start_step = states['iter']
        model.load_state_dict(model_params)
        optimizer.load_state_dict(optimizer_params)



    for t in range(start_step,total_steps):
        model.train()
        input,gt = get_a_batch_from_long_sequence(train_dataset,batch_size,context_len,device)
        logits = model(input)
        loss = cross_entropy(logits,gt)
        curr_lr = get_lr_cosine_schedule(t,max_lr,min_lr,warmup_iters,total_steps)

        optimizer.zero_grad()
        loss.backward()
        for group in optimizer.param_groups:
            group['lr'] = curr_lr
        optimizer.step()

        if t%print_every ==0 or t ==total_steps-1:
            val_loss,perplexity = evaluate(model,val_dataset,batch_size,context_len,device)
            logger.info(f'at step:{t},train_loss:{loss.cpu().item()},val_loss:{val_loss},perplexity:{perplexity}')
            data_logger.info(f'{t},{loss.cpu().item()},{val_loss},{curr_lr}')

            if use_wandb:
                metrics = {
                    'train/loss':loss.cpu().item(),
                    'val/loss':val_loss,
                    'val/perplexity':perplexity,
                    'curr_lr':curr_lr,
                    'step':t,
                    'epoch':t/steps_per_epoch
                }
                wandb.log(metrics)
            
            if val_loss <best_val_loss:
                best_val_loss = val_loss
                state_dict = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'iter':t}
                torch.save(state_dict,checkpoint_save_dir+'/best.pt')

            if t>0 and t%save_every==0:
                state_dict = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'iter':t}
                torch.save(state_dict,checkpoint_save_dir+'/latest.pt')

            if t>0 and (t+1)%steps_per_epoch==0:
                epoch = (t+1)//steps_per_epoch
                state_dict = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'iter':t}
                torch.save(state_dict,checkpoint_save_dir+f'/epoch_{epoch}.pt')


def sample(model,prompt,id_to_token_table,max_len=1000,temp=1,top_p=0.95)->Int[Tensor,'seq_len']:
    '''
    Args:
     prompt :Int[Tensor,'prompt_len']
    '''
    input = prompt
    input = torch.unsqueeze(input,dim=0) # add batch size
    output = []
    
    model.eval()
    with torch.no_grad():
        for _ in range(max_len):
            logits = model(input)
            last_logit = logits[:,-1,:] # shape [1,vocab_size]
            last_logit/=temp
            scores = softmax(last_logit,dim=-1)
            sorted_scores,sorted_indices = torch.sort(scores,dim=-1,descending=True)
            cumulative_scores = torch.cumsum(sorted_scores,dim=-1)
            num_to_keep = torch.sum(cumulative_scores<top_p)+1
            scores.scatter_(-1,sorted_indices[:,num_to_keep:],0)

            next_token = torch.multinomial(scores,num_samples=1)
            output.append(next_token.item())
            if id_to_token_table[next_token.item()] ==b'<|endoftext|>':
                break
          
            input = torch.cat([input,next_token],dim=-1)


    return torch.tensor(output,dtype=torch.int64)




        




        
                
                





    
