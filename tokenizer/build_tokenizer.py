import os
import sentencepiece as spm

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
TOKENIZER_DIR = os.path.dirname(__file__)

def train_tokenizer(lang, vocab_size):
    print(f"Training tokenizer for {lang}...")
    input_file = os.path.join(DATA_DIR, f"train.{lang}")
    model_prefix = os.path.join(TOKENIZER_DIR, lang)
    
    if not os.path.exists(input_file):
        print(f"Warning: {input_file} does not exist. Skipping.")
        return
        
    # We add target language tokens to English tokenizer so it doesn't split <hi> or <te>
    # Even though they are present in the english side, sentencepiece might split them unless specified as user defined symbols.
    user_defined_symbols = ""
    if lang == "en":
        user_defined_symbols = "--user_defined_symbols=<hi>,<te>"

    spm.SentencePieceTrainer.train(
        f"--input={input_file} --model_prefix={model_prefix} "
        f"--vocab_size={vocab_size} --character_coverage=0.9995 --model_type=bpe "
        f"--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 "
        f"--pad_piece=<pad> --unk_piece=<unk> --bos_piece=<s> --eos_piece=</s> "
        f"{user_defined_symbols}"
    )
    print(f"Created {model_prefix}.model and {model_prefix}.vocab")

if __name__ == "__main__":
    vocab_size = 16000
    train_tokenizer("en", vocab_size)
    train_tokenizer("hi", vocab_size)
    train_tokenizer("te", vocab_size)
