from typing import Dict,List,Tuple,Iterator,Iterable
import pickle
import regex as re


def get_pair(parts:list[bytes])->list[tuple[bytes,bytes]]:
    result = []
    for i in range(len(parts)-1):
        result.append((parts[i],parts[i+1]))

    return result


class BpeTokenizer(object):
    def __init__(
            self,
            vocab:Dict[int,bytes],
            merges:List[Tuple[bytes,bytes]],
            special_tokens:List[str]|None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = None
        if special_tokens is not None:
            self.special_tokens = set(token for token in special_tokens)
        self.reverse_vocab = {v:k for k,v in self.vocab.items()}
        
        # low rank(i) means high priority
        self.merge_ranks = {merge:i for i,merge in enumerate(self.merges)}


        


    @classmethod
    def from_files(
        cls,
        vocab_filepath:str,
        merges_filepath:str,
        special_tokens:List[str]|None=None):
        vocab,merges = None,None
        with open(vocab_filepath,'rb') as f_vocab,open(merges_filepath,'rb') as f_merge:
            vocab,merges = pickle.load(f_vocab),pickle.load(f_merge)

        return cls(vocab,merges,special_tokens)
    
    def _tokenize_single(self,token_bytes:bytes)->list[int]:
        if len(token_bytes)==0:
            return []
        # maybe speical token or single byte token
        if token_bytes in self.reverse_vocab:
            return [self.reverse_vocab[token_bytes]]
        

        parts = [token_bytes[i:i+1] for i in range(len(token_bytes))]
        while len(parts)>1:
            pairs = get_pair(parts)
            best_merge_pair = min(pairs,key=lambda p:self.merge_ranks.get(p,float('inf')))
            if self.merge_ranks.get(best_merge_pair,float('inf')) ==float('inf'):
                # can't find pair to merge ,stop now
                break

            new_parts = []
            i =0
            while i <len(parts):
                if i+1<len(parts) and (parts[i]==best_merge_pair[0] and parts[i+1]==best_merge_pair[1]):
                    new_parts.append(b''.join(best_merge_pair))
                    i+=2
                else:
                    new_parts.append(parts[i])
                    i+=1

            parts = new_parts

        # end of while loop
        result = [self.reverse_vocab[part] for part in parts]
        return result
        

    def _tokenize(self,pre_tokens:list[str])->list[int]:
        token_bytes = [t.encode('utf-8') for t in pre_tokens]
        result:list[int] = []
        for t in token_bytes:
            # bytes token can be split into multi
            tokend_ids = self._tokenize_single(t)
          
            result.extend(tokend_ids)
        return result

        
        
    def _pre_tokenize(self,text:str)->list[str]:
        PAT= r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        split_pattern = None
        if self.special_tokens is not None:
            split_pattern = '|'.join(re.escape(token) for token in self.special_tokens)
            split_pattern = f'({split_pattern})'
        
        if not split_pattern:
            return [m.group(0) for m in re.finditer(PAT,text) ]
        else:
            result = []
            sub_chunks = re.split(split_pattern,text)
            for sub in sub_chunks:
                if sub is None or sub =='':
                    continue
                if sub in self.special_tokens:
                    result.append(sub)
                else:
                    matches = re.finditer(PAT,sub)
                    for m in matches:
                        result.append(m.group(0))
            return result
        

    def encode(self,text:str)->list[int]:
        pre_tokens = self._pre_tokenize(text)
        result = self._tokenize(pre_tokens)
        return result
    

    def encode_iterable(self,iterable:Iterable[str])->Iterator[int]:
        for str in iterable:
            ids = self.encode(str)
            for id in ids:
                yield id

    def decode(self,ids:list[int])->str:
        byte_strs = [self.vocab[id] for id in ids]

        whole_byte_str = b''.join(byte_strs)

        result = whole_byte_str.decode('utf-8',errors='replace')
        return result


    

    
   




