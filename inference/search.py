import torch

def greedy_decode(model, src, max_len, start_symbol, eos_symbol, device):
    """
    Greedy decoding for a single sequence.
    src shape: [1, seq_len]
    """
    model.eval()
    with torch.no_grad():
        src = src.to(device)
        src_mask = model._pad_mask(src)
        memory = model.encoder(src, src_mask)
        
        ys = torch.ones(1, 1).fill_(start_symbol).type(torch.long).to(device)
        for i in range(max_len - 1):
            tgt_mask = model._subsequent_mask(ys)
            pad_mask_tgt = model._pad_mask(ys)
            mask_self_attn = torch.logical_or(tgt_mask, pad_mask_tgt)
            
            out = model.decoder(ys, memory, src_mask, mask_self_attn)
            prob = model.linear(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            next_word = next_word.item()
            
            ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word)], dim=1)
            if next_word == eos_symbol:
                break
        return ys.squeeze(0)

def beam_search_decode(model, src, max_len, start_symbol, eos_symbol, device, beam_size=3):
    """
    Beam search decoding for a single sequence.
    """
    model.eval()
    with torch.no_grad():
        src = src.to(device)
        src_mask = model._pad_mask(src)
        memory = model.encoder(src, src_mask)
        
        # Init beams: list of tuples (sequence_tensor, log_prob)
        beams = [(torch.ones(1, 1).fill_(start_symbol).type(torch.long).to(device), 0.0)]
        completed_beams = []
        
        for _ in range(max_len - 1):
            new_beams = []
            for seq, score in beams:
                if seq[0, -1].item() == eos_symbol:
                    completed_beams.append((seq, score))
                    continue
                
                tgt_mask = model._subsequent_mask(seq)
                pad_mask_tgt = model._pad_mask(seq)
                mask_self_attn = torch.logical_or(tgt_mask, pad_mask_tgt)
                
                out = model.decoder(seq, memory, src_mask, mask_self_attn)
                prob = torch.log_softmax(model.linear(out[:, -1]), dim=-1)
                
                topk_probs, topk_indices = torch.topk(prob, beam_size, dim=1)
                for i in range(beam_size):
                    next_word = topk_indices[0, i].item()
                    next_score = topk_probs[0, i].item()
                    new_seq = torch.cat([seq, torch.ones(1, 1).type_as(src.data).fill_(next_word)], dim=1)
                    new_beams.append((new_seq, score + next_score))
            
            if len(new_beams) == 0:
                break
                
            new_beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]
            beams = new_beams
            
        # Combine and pick best
        completed_beams.extend(beams)
        completed_beams = sorted(completed_beams, key=lambda x: x[1], reverse=True)
        return completed_beams[0][0].squeeze(0)
