import re
import os
from collections import defaultdict
from multiprocessing import Pool

from .pretokenization_example import find_chunk_boundaries


######### Helpers #########

def process_segment(pretok_pattern: re.Pattern, segment: str) -> list[bytes]:
    # find all matches of pre-token pattern
    pretokens = [m.group(0) for m in pretok_pattern.finditer(segment)]
    # convert each pre-token to bytes
    return [pt.encode('utf-8') for pt in pretokens]

def pre_tokenize(text: str) -> list[bytes]:


######### Main function #########

def train_bpe(
    input_path,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    # ------------------------------------------------------
    # Step 1: Load and split text using special tokens
    # ------------------------------------------------------

    with open(input_path, 'r', encoding='utf-8') as f:
        boundaries = find_chunk_boundaries(f, 4, b"<|endoftext|>")
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start)
            #TODO pre_tokenize function
    
    # initialize vocab with special tokens
    vocab = {i: token.encode('utf-8') for i, token in enumerate(special_tokens)}
    index = len(special_tokens)
    
    # split text on special tokens
    special_pattern = re.compile(r'|'.join(re.escape(token) for token in special_tokens))
    text_segments = special_pattern.split(text)
    text_segments = [segment for segment in text_segments if segment.strip()]

    # ------------------------------------------------------
    # Step 2: Pre-tokenize with regex and multiprocessing
    # ------------------------------------------------------

    pretok_pattern = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d|"""  # contractions
        r"""[^\s"'`()\[\]{}:;,.!?]+|"""  # words/numbers
        r"""["'`()\[\]{}:;,.!?]|"""     # punctuation
        r"""\s+""",                      # whitespace
        re.VERBOSE                       # allow readable pattern
    )

    with Pool() as pool:
        all_pretokens = pool.starmap(process_segment, [(pretok_pattern, segment) for segment in text_segments])
    
    # flatten list of lists into a single list of token sequences
    token_sequences: list[list[bytes]] = []
    for seg_pretoks in all_pretokens:
        token_sequences.extend([[b] for b in seg_pretoks])
    
    # ------------------------------------------------------
    # Step 3: Initialize vocabulary
    # ------------------------------------------------------

    unique_bytes = set()

    for seq in token_sequences:
        unique_bytes.update(seq)
    unique_bytes = list(unique_bytes)
    
    # add special tokens to vocab
    special_bytes = [st.encode('utf-8') for st in special_tokens]

    # create initial vocab
    initial_vocab = unique_bytes + special_bytes
    current_vocab_size = len(initial_vocab)
    if current_vocab_size > vocab_size:
        raise ValueError(
            f"Initial vocabulary size ({current_vocab_size}) exceeds target ({vocab_size})."
        )

    # map from integer IDs to byte sequences
    vocab: dict[int, bytes] = {i: token for i, token in enumerate(initial_vocab)}
    
    # ------------------------------------------------------
    # Step 4: Initialize pair counts (efficient tracking)
    # ------------------------------------------------------
    
    pair_counts = defaultdict(int)
    for seq in token_sequences:
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i+1])
            pair_counts[pair] += 1
    
    # ------------------------------------------------------
    # Step 5: BPE training loop (merge most frequent pairs)
    # ------------------------------------------------------

    merges: list[tuple[bytes, bytes]] = []
    
    while current_vocab_size < vocab_size and pair_counts:
        most_frequent = max(pair_counts, key=lambda p: pair_counts[p])
        a, b = most_frequent
        merges.append((a, b))
        
        new_token = a + b
        vocab[current_vocab_size] = new_token
        current_vocab_size += 1

        # update sequences and pair counts efficiently
        for seq_idx in range(len(token_sequences)):
            seq = token_sequences[seq_idx]
            new_seq = []
            i = 0

            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i+1]) == (a, b):
                    new_seq.append(new_token)
                    
                    # Remove (a, b)
                    pair_counts[(a, b)] -= 1
                    if pair_counts[(a, b)] == 0:
                        del pair_counts[(a, b)]

                    # Remove (prev, a) if there's a previous token
                    if i > 0:
                        prev = seq[i-1]
                        old_pair = (prev, a)
                        pair_counts[old_pair] -= 1
                        if pair_counts[old_pair] == 0:
                            del pair_counts[old_pair]

                    # Remove (b, next) if there's a next token
                    if i + 2 < len(seq):
                        next_tok = seq[i+2]
                        old_pair = (b, next_tok)
                        pair_counts[old_pair] -= 1
                        if pair_counts[old_pair] == 0:
                            del pair_counts[old_pair]

                    # Add (prev, new_token) if there's a previous token
                    if i > 0:
                        prev = seq[i-1]
                        new_pair = (prev, new_token)
                        pair_counts[new_pair] += 1

                    # Add (new_token, next) if there's a next token
                    if i + 2 < len(seq):
                        next_tok = seq[i+2]
                        new_pair = (new_token, next_tok)
                        pair_counts[new_pair] += 1

                    # Skip next token since we merged it
                    i += 2

                else:
                    # No merge: add current token to new sequence
                    new_seq.append(seq[i])
                    i += 1

            # Update the sequence with merged tokens
            token_sequences[seq_idx] = new_seq

    return vocab, merges

