import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import torch
import sentencepiece as spm
from models.Transformer import Transformer
from inference.search import greedy_decode, beam_search_decode

def translate(text, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    TOKENIZER_DIR = os.path.dirname(os.path.dirname(__file__)) + "/tokenizer"
    MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
    
    # Load Source Tokenizer
    src_sp_model = spm.SentencePieceProcessor(model_file=os.path.join(TOKENIZER_DIR, "en.model"))
    
    src_ids = src_sp_model.encode(text, out_type=int)
    src_ids = [src_sp_model.bos_id()] + src_ids + [src_sp_model.eos_id()]
    src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)

    for lang in ["hi", "te"]:
        model_path = os.path.join(MODEL_DIR, f"transformer_en_{lang}_best.pt")
        if not os.path.exists(model_path):
            print(f"[{lang.upper()}] Model not found at {model_path}. Skipping.")
            continue
            
        tgt_sp_model = spm.SentencePieceProcessor(model_file=os.path.join(TOKENIZER_DIR, f"{lang}.model"))
        
        # Load Model
        model = Transformer(
            src_vocab_size=src_sp_model.get_piece_size(),
            tgt_vocab_size=tgt_sp_model.get_piece_size(),
            max_len=args.max_len,
            d_model=args.d_model,
            heads_num=args.heads,
            d_ff=args.d_ff,
            N=args.layers,
            device=device
        )
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()

        # Decode
        if args.search == "beam":
            output_ids = beam_search_decode(
                model, src_tensor, args.max_len, 
                tgt_sp_model.bos_id(), tgt_sp_model.eos_id(), 
                device, beam_size=args.beam_size
            )
        else:
            output_ids = greedy_decode(
                model, src_tensor, args.max_len, 
                tgt_sp_model.bos_id(), tgt_sp_model.eos_id(), 
                device
            )
            
        output_text = tgt_sp_model.decode(output_ids.tolist())
        print(f"[{lang.upper()}] Translation: {output_text}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translation Inference Tool")
    parser.add_argument("text", type=str, help="Text to translate")
    parser.add_argument("--search", type=str, default="beam", choices=["greedy", "beam"])
    parser.add_argument("--beam_size", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--d_ff", type=int, default=2048)
    
    args = parser.parse_args()
    translate(args.text, args)
