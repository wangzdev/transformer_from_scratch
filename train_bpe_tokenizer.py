import base64
import functools
import multiprocessing
import os
import pickle
import regex as re
from typing import List,Tuple,Dict,BinaryIO,Set

def split_text(
        file:BinaryIO,
        desired_num_chunks:int,
        split_special_token:bytes
        )->list[int]:
    assert isinstance(split_special_token,bytes),'split special token should be bytestring'
    file.seek(0,os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    chunk_size = file_size//desired_num_chunks
    boundries = [i*chunk_size for i in range(desired_num_chunks+1)]
    boundries[-1] = file_size

    mini_chunk_size = 4096
    for bi in range(1,desired_num_chunks):
        initial_posi = boundries[bi]
        file.seek(initial_posi)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b'':
                boundries[bi]=file_size
                break
            find_idx = mini_chunk.find(split_special_token)
            if find_idx!=-1:
                boundries[bi]=initial_posi+find_idx
                break
            initial_posi+=mini_chunk_size

    return sorted(set(boundries))




def pretokenize(chunk:str,special_tokens:List[str])->Dict[str,int]:
    '''
    Returns:
      dict of <pretoken,count> 
    '''
    result = dict()
    split_patten = '|'.join(re.escape(token) for token in special_tokens)
    sub_chunks = re.split(split_patten,chunk)

    pre_token_pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    for sub in sub_chunks:
        matches = re.finditer(pre_token_pattern,sub)
        for m in matches:
            token = m.group(0)
            if token in result:
                result[token]+=1
            else:
                result[token]=1
    return result


def combine_tokens_count(tokens_count:List[Dict[str,int]])->Dict[int,Tuple[Tuple[bytes,...],int]]:
    '''
     Combine the results of tokens splited by processes
    Returns:
     id -> [tuple of bytes ,count]
     assign an id to each tuple of bytes
    '''
    temp = {}
    for d in tokens_count:
        for s,i in d.items():
            bs = s.encode('utf-8')
            bs_tuple = tuple(bs[i:i+1] for i in range(len(bs)))
            if bs_tuple in temp:
                temp[bs_tuple]+=i
            else:
                temp[bs_tuple]=i

    result:Dict[int,List[Tuple[bytes,...],int]] ={}
    for i,(tuple_bytes,count) in enumerate(temp.items()):
        # use list as we need to revise it later
        # dbg
        if count == 0:
            raise ValueError(f'in combine_tokens_count,count 0 ,{tuple_bytes}')

        # dbg end
        result[i] = [tuple_bytes,count]

    return result


def get_byte_pair_from_a_tuple(
        tuple_bytes:Tuple[bytes,...],
        count:int
        )->Dict[Tuple[bytes,bytes],int]:
    result = {}
    for i in range(len(tuple_bytes)-1):
        pair = (tuple_bytes[i],tuple_bytes[i+1])
        if pair in result:
            result[pair]+=count
        else:
            result[pair] =count

    return result
    

def construct_byte_pair_table(
        bytes_token_count:Dict[int,Tuple[Tuple[bytes,...],int]],
        byte_pair_table:Dict[Tuple[bytes,bytes],int],
        cache:Dict[Tuple[bytes,bytes],Set[int]])->None:
    byte_pair_table.clear()
    cache.clear()
    for id,bytes_and_count in bytes_token_count.items():
        tuple_bytes = bytes_and_count[0]
        count = bytes_and_count[1]
        if len(tuple_bytes)==1:
            continue
        

        result = get_byte_pair_from_a_tuple(tuple_bytes,count)
        for pair,pair_count in result.items():
            if pair in byte_pair_table:
                byte_pair_table[pair]+=pair_count
            else:
                byte_pair_table[pair] =pair_count
            if pair in cache:
                cache[pair].add(id)
            else:
                cache[pair] = set()
                cache[pair].add(id)


def update_tuple_bytes(
        bytes_token_count:Dict[int,Tuple[Tuple[bytes,...],int]],
        ori_tuple_bytes_id:int,
        to_merge_pair:Tuple[bytes,bytes],
        ):
    merged_tuple_bytes = bytes_token_count[ori_tuple_bytes_id][0]
    count = bytes_token_count[ori_tuple_bytes_id][1]
    ori_pair_count = get_byte_pair_from_a_tuple(merged_tuple_bytes,count)
    affected_pairs = {}
    new_added_pairs = {}
    new_token = b''.join(to_merge_pair)
 
    while True:
        found = False
        temp = []
        for i in range(len(merged_tuple_bytes)-1):
            if merged_tuple_bytes[i]==to_merge_pair[0] and merged_tuple_bytes[i+1] == to_merge_pair[1]:
                found = True
                temp.append(new_token)
               
                for j in range(i+2,len(merged_tuple_bytes)):
                    temp.append(merged_tuple_bytes[j])
                merged_tuple_bytes = tuple(t for t in temp)
                # start over
                break
            else:
                # not found match to_merge pair
                temp.append(merged_tuple_bytes[i])
        
        # end of for loop
        if not found:
            # it is over ,no pairs to merge in the original tuple bytes
            break

    # end of while loop
    # update now
    new_pair_count = get_byte_pair_from_a_tuple(merged_tuple_bytes,count)
    for new_key,new_count in new_pair_count.items():
        # debug
        if new_count ==0:
            raise ValueError(f'impossible ,new count:{new_count},tuple bytes count:{count},merged tuple:{merged_tuple_bytes}')

        # debug end
        if new_key not in ori_pair_count:
            # new_key only appears once ,so it's safe not to check whether it is in new_added_pairs
            new_added_pairs[new_key]=new_count
        else:
            # new_key in ori pairs ,check if count same
            ori_count = ori_pair_count[new_key]
            if ori_count > new_count:
                 # new_key only appears once
                affected_pairs[new_key] = ori_count - new_count
            elif ori_count < new_count:
                raise ValueError(f'impossible, ori count:{ori_count} less than new count:{new_count},{merged_tuple_bytes}')
            
    
    for ori_key,ori_count in ori_pair_count.items():
        if ori_key not in new_pair_count:
            affected_pairs[ori_key]=ori_count

    bytes_token_count[ori_tuple_bytes_id][0] = merged_tuple_bytes

   
    return affected_pairs,new_added_pairs

 



def tokenize_helper(
        vocab:Dict[int,bytes],
        mergers:List[Tuple[bytes,bytes]],
        vocab_size:int,
        bytes_token_count:Dict[int,Tuple[Tuple[bytes,...],int]],
        )->None:
    byte_pair_table:Dict[Tuple[bytes,bytes],int] = dict()

    cache:Dict[Tuple[bytes,bytes],Set[int]] = {}

    construct_byte_pair_table(bytes_token_count,byte_pair_table,cache)
    print(f'after construction,bytes_token_count dict size:{len(bytes_token_count)},byte_pair_table size:{len(byte_pair_table)}')
   
    token_id = len(vocab)
    while True:
        if len(vocab)==vocab_size:
            print(f'tokenize finished ,with vocab size:{vocab_size}')
            break
        
        max_count =1
        max_pairs:List[Tuple[bytes,bytes]] = []
        for pair,count in byte_pair_table.items():
            if count == max_count:
                max_pairs.append(pair)
            elif count > max_count:
                max_count = count
                del max_pairs[:]
                max_pairs.append(pair)
        
        assert len(max_pairs)>0,f'max_pairs len is 0,vocab current size:{len(vocab)},pair_count_table size:{len(byte_pair_table)}'

        to_merge_pair = max(max_pairs)
        vocab_token = b''.join(to_merge_pair)
        vocab[token_id]=vocab_token
        token_id+=1

        mergers.append(to_merge_pair)


        if to_merge_pair not in cache:
            raise ValueError(f'impossible ,to_merge_pair not in cache:{to_merge_pair}')
        
        original_tuple_bytes_ids:Set[int] = cache[to_merge_pair]
        for tuple_bytes_id in original_tuple_bytes_ids:
            # dbg
            original_tuple_bytes = bytes_token_count[tuple_bytes_id][0]
            original_tuple_bytes_count = bytes_token_count[tuple_bytes_id][1] 
            # dbg end
            affected_pairs,new_added_pairs = update_tuple_bytes(bytes_token_count,tuple_bytes_id,to_merge_pair)

            for affect_pair,count in affected_pairs.items():
                if affect_pair not in byte_pair_table:
                    raise ValueError(f'impossible , affetec pair not in pair table:{affect_pair},with count:{count},to merge:{to_merge_pair},ori:{original_tuple_bytes}')
                byte_pair_table[affect_pair]-=count
                if byte_pair_table[affect_pair]<0:
                    raise ValueError(f'update affect pair ,now pair count less than 0:{affect_pair},to merge pair:{to_merge_pair},original tuple bytes:{original_tuple_bytes}')
                
                if byte_pair_table[affect_pair]==0:
                    del byte_pair_table[affect_pair]
                
            for new_pair ,count in new_added_pairs.items():
                if new_pair in byte_pair_table:
                    byte_pair_table[new_pair]+=count
                else:
                    byte_pair_table[new_pair]=count

                if new_pair in cache:
                    cache[new_pair].add(tuple_bytes_id)
                else:
                    cache[new_pair] = set()
                    cache[new_pair].add(tuple_bytes_id)

        # now update
        del cache[to_merge_pair]
        if to_merge_pair in byte_pair_table:
            del byte_pair_table[to_merge_pair]

                




def train(
        file_path:str|os.PathLike,
        vocab_size:int,
        special_tokens:List[str]
        )->Tuple[Dict[int,bytes],List[Tuple[bytes,bytes]]]:
    min_vocab_size = 256+len(special_tokens)
    if vocab_size < min_vocab_size:
        raise ValueError(f'vocab size not right:{vocab_size}')
    
    vocab = dict()
    merges = []
    for index,s in enumerate(special_tokens):
        vocab[index] = s.encode('utf-8')

    for i in range(256):
        index+=1
        vocab[index]=bytes([i])

    if vocab_size == min_vocab_size:
        return vocab,merges


    with open(file=file_path,mode='rb') as f:
        num_processes = 4
        split_special_token = b'<|endoftext|>'
        boundries = split_text(f,num_processes,split_special_token)
        print(f'boundires:{boundries}')
        chunks = []
        for start,end  in zip(boundries[:-1],boundries[1:]):
            f.seek(start)
            chunk = f.read(end-start)
            chunk = chunk.decode(encoding='utf-8',errors='ignore')
            chunks.append(chunk)

        split_special_token_str = split_special_token.decode('utf-8')
        if split_special_token_str not in special_tokens:
            print(f'endofText not in special tokens:{special_tokens},now append it')
            special_tokens.append(split_special_token_str)

    print(f'chunks size for multi process:{len(chunks)}')
    results:List[Dict[str,int]] = None
    with multiprocessing.Pool() as pool:
        pretokenize_partial = functools.partial(pretokenize,special_tokens=special_tokens)
        results = pool.map(pretokenize_partial,chunks)

    token_bytes_count = combine_tokens_count(results)

    merges:List[Tuple[bytes,bytes]] =[]
    tokenize_helper(vocab,merges,vocab_size,token_bytes_count)
    return vocab,merges


def save_tokenizer_with_pickle(
        result:Tuple[Dict[int,bytes],List[Tuple[bytes,bytes]]],
        vocab_path:str,
        merges_path:str):
    vocab,merges = result
    with open(vocab_path,'wb') as f_v,open(merges_path,'wb') as f_m:
        pickle.dump(vocab,f_v)
        pickle.dump(merges,f_m)

def save_tokenizer(result:Tuple[Dict[int,bytes],List[Tuple[bytes,bytes]]],path:str):
    vocab,merges = result
    with open(path,'w',encoding='utf-8') as f:
        for _,bytes in vocab.items():
            bytes = base64.b64encode(bytes).decode('utf-8')
            f.write(f'{bytes}\n')

        f.write('\n') # delimeter
        for part1,part2 in merges:
            part1 = base64.b64encode(part1).decode('utf-8')
            part2 = base64.b64encode(part2).decode('utf-8')
            f.write(f'{part1} {part2}\n')

def load_tokenizer(path:str)->Tuple[Dict[int,bytes],List[Tuple[bytes,bytes]]]:
    vocab = dict()
    merges = []

    with open(path,'r',encoding='utf-8') as f:
        for idx,line in enumerate(f):
            line = line.strip()
            if not line:
                break
            vocab[idx] = base64.b64decode(line.encode('utf-8'))

        # reaching here means we reach merges
        for line in f:
            line = line.strip()
            if not line:
                continue
            part1,part2 = line.split()
            part1 = base64.b64decode(part1.encode('utf-8'))
            part2 = base64.b64decode(part2.encode('utf-8'))
            merges.append((part1,part2))

    return vocab,merges









    

    


    

