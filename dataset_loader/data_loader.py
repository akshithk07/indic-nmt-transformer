import os
import torch
from torch.utils.data import Dataset
import sentencepiece as spm

class TranslationDataset(Dataset):
    def __init__(self, src_file, tgt_file, src_spm_path, tgt_spm_path, max_len=128):
        self.max_len = max_len
        
        # Load tokenizers
        self.src_sp_model = spm.SentencePieceProcessor(model_file=src_spm_path)
        self.tgt_sp_model = spm.SentencePieceProcessor(model_file=tgt_spm_path)
        
        self.pad_id = self.src_sp_model.pad_id()
        self.bos_id = self.src_sp_model.bos_id()
        self.eos_id = self.src_sp_model.eos_id()
        
        # Load sentences
        self.src_sentences = []
        self.tgt_sentences = []
        
        with open(src_file, 'r', encoding='utf-8') as f:
            self.src_sentences = f.readlines()
        with open(tgt_file, 'r', encoding='utf-8') as f:
            self.tgt_sentences = f.readlines()
            
        assert len(self.src_sentences) == len(self.tgt_sentences), "Source and target files must have the same number of lines"
        
        # Filter out empty parallel sentences (which we used for alignment padding)
        valid_src = []
        valid_tgt = []
        for src, tgt in zip(self.src_sentences, self.tgt_sentences):
            src = src.strip()
            tgt = tgt.strip()
            if src and tgt:
                valid_src.append(src)
                valid_tgt.append(tgt)
                
        self.src_sentences = valid_src
        self.tgt_sentences = valid_tgt

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src_text = self.src_sentences[idx]
        tgt_text = self.tgt_sentences[idx]

        # Tokenize (returns a list of ints)
        src_ids = self.src_sp_model.encode(src_text, out_type=int)
        tgt_ids = self.tgt_sp_model.encode(tgt_text, out_type=int)

        # Add BOS and EOS tokens
        # Target needs BOS to start decoding, and EOS to stop.
        # Source needs nothing, or maybe just EOS, but let's standardise on BOS and EOS.
        tgt_ids = [self.bos_id] + tgt_ids + [self.eos_id]
        
        # Usually Transformer implementations assume source is just padded, maybe EOS too.
        # Let's add BOS and EOS for source as well.
        src_ids = [self.bos_id] + src_ids + [self.eos_id]

        # Truncate if necessary (leaving room for BOS/EOS)
        if len(src_ids) > self.max_len:
            src_ids = src_ids[:self.max_len]
            src_ids[-1] = self.eos_id
        if len(tgt_ids) > self.max_len:
            tgt_ids = tgt_ids[:self.max_len]
            tgt_ids[-1] = self.eos_id

        # Pad sequences
        src_pad_len = self.max_len - len(src_ids)
        tgt_pad_len = self.max_len - len(tgt_ids)

        src_tensor = torch.tensor(src_ids + [self.pad_id] * src_pad_len, dtype=torch.long)
        tgt_tensor = torch.tensor(tgt_ids + [self.pad_id] * tgt_pad_len, dtype=torch.long)

        return src_tensor, tgt_tensor

    def get_vocab_size(self, is_src=True):
        if is_src:
            return self.src_sp_model.get_piece_size()
        return self.tgt_sp_model.get_piece_size()
