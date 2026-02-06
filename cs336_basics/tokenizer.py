import regex as re
from typing import List, Dict, Tuple, Iterable, Iterator
from collections import defaultdict

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(
        self, 
        vocab: Dict[int, bytes], 
        merges: List[Tuple[bytes, bytes]], 
        special_tokens: List[str] = None
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []
        self.token_to_id = {v: k for k, v in vocab.items()}
        self.merge_priority = {merge: i for i, merge in enumerate(merges)}
    
    def _split_by_special_tokens(self, text: str) -> List[Tuple[str, bool]]:
        if not self.special_tokens:
            return [(text, False)] if text else []
        
        sorted_special = sorted(self.special_tokens, key=len, reverse=True)
        escaped = [re.escape(st) for st in sorted_special]
        pattern = '(' + '|'.join(escaped) + ')'
        
        parts = re.split(pattern, text)
        result = []
        special_set = set(self.special_tokens)
        for part in parts:
            if not part:
                continue
            is_special = part in special_set
            result.append((part, is_special))
        return result
    
    def _apply_bpe(self, token_bytes: bytes) -> List[int]:
        if not token_bytes:
            return []
        
        if token_bytes in self.token_to_id:
            return [self.token_to_id[token_bytes]]
        
        tokens = [bytes([b]) for b in token_bytes]
        
        while len(tokens) >= 2:
            best_pair = None
            best_priority = float('inf')
            
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                if pair in self.merge_priority:
                    priority = self.merge_priority[pair]
                    if priority < best_priority:
                        best_priority = priority
                        best_pair = pair
            
            if best_pair is None:
                break
            
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        
        return [self.token_to_id[t] for t in tokens]
    
    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        
        result = []
        segments = self._split_by_special_tokens(text)
        
        for segment, is_special in segments:
            if is_special:
                st_bytes = segment.encode('utf-8')
                result.append(self.token_to_id[st_bytes])
            else:
                pre_tokens = re.findall(GPT2_SPLIT_PATTERN, segment)
                for pre_token in pre_tokens:
                    pre_token_bytes = pre_token.encode('utf-8')
                    ids = self._apply_bpe(pre_token_bytes)
                    result.extend(ids)
        
        return result
    
    def decode(self, ids: List[int]) -> str:
        if not ids:
            return ""
        byte_sequence = b''.join(self.vocab[id] for id in ids)
        return byte_sequence.decode('utf-8', errors='replace')
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            for token_id in self.encode(line):
                yield token_id

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    num_processes: int = 4
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    pattern = GPT2_SPLIT_PATTERN
    
    vocab: Dict[int, bytes] = {}
    idx = 0
    
    for token in special_tokens:
        vocab[idx] = token.encode('utf-8')
        idx += 1
    
    for i in range(256):
        vocab[idx] = bytes([i])
        idx += 1
    
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    pre_token_counts: Dict[Tuple[bytes, ...], int] = defaultdict(int)
    
    if special_tokens:
        special_pattern = "|".join(re.escape(tok) for tok in special_tokens)
        segments = re.split(special_pattern, text)
    else:
        segments = [text]
    
    for segment in segments:
        if not segment:
            continue
        
        matches = re.findall(pattern, segment)
        for match in matches:
            token_bytes = tuple(bytes([b]) for b in match.encode('utf-8'))
            pre_token_counts[token_bytes] += 1
    
    pair_counts: Dict[Tuple[bytes, bytes], int] = defaultdict(int)
    for word, count in pre_token_counts.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += count
    
    merges: List[Tuple[bytes, bytes]] = []
    num_merges = vocab_size - len(vocab)
    
    for _ in range(num_merges):
        if not pair_counts:
            break
        
        best_pair = max(
            pair_counts.keys(),
            key=lambda p: (pair_counts[p], p)
        )
        
        if pair_counts[best_pair] <= 0:
            break
        
        merges.append(best_pair)
        
        new_token = best_pair[0] + best_pair[1]
        vocab[idx] = new_token
        idx += 1
        
        new_pre_token_counts: Dict[Tuple[bytes, ...], int] = {}
        
        for word, count in pre_token_counts.items():
            has_pair = False
            for i in range(len(word) - 1):
                if word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                    has_pair = True
                    break
            
            if not has_pair:
                new_pre_token_counts[word] = count
                continue
            
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] -= count
            
            new_word = []
            i = 0
            while i < len(word):
                if (i < len(word) - 1 and 
                    word[i] == best_pair[0] and 
                    word[i + 1] == best_pair[1]):
                    new_word.append(new_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            
            new_word = tuple(new_word)
            
            for i in range(len(new_word) - 1):
                pair = (new_word[i], new_word[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + count
            
            if new_word in new_pre_token_counts:
                new_pre_token_counts[new_word] += count
            else:
                new_pre_token_counts[new_word] = count
        
        pre_token_counts = new_pre_token_counts
        pair_counts = {p: c for p, c in pair_counts.items() if c > 0}
    
    return vocab, merges