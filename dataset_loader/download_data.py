import os
from datasets import load_dataset
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

def process_and_save(opus_lang, sam_lang, tgt_lang_code):
    print(f"Processing English to {tgt_lang_code}...")
    
    en_lines = []
    hi_lines = []
    te_lines = []
    
    # 1. OPUS100
    try:
        print(f"Loading opus100 en-{opus_lang} (train)...")
        opus = load_dataset("opus100", f"en-{opus_lang}", split="train", streaming=True)
        count = 0
        for item in opus:
            tr = item['translation']
            en_text = tr['en'].replace('\n', ' ').strip()
            tgt_text = tr[opus_lang].replace('\n', ' ').strip()
            if en_text and tgt_text:
                en_lines.append(f"<{tgt_lang_code}> " + en_text)
                if tgt_lang_code == 'hi':
                    hi_lines.append(tgt_text)
                    te_lines.append("")
                else:
                    hi_lines.append("")
                    te_lines.append(tgt_text)
                count += 1
                if count >= 300000:  # Take 300k from OPUS
                    break
    except Exception as e:
        print(f"Failed OPUS100 {opus_lang}: {e}")

    # 2. Samanantar
    try:
        print(f"Loading ai4bharat/samanantar {sam_lang} (train)...")
        # Samanantar doesn't have a streaming config easily without a login sometimes, let's try standard load
        sam = load_dataset("ai4bharat/samanantar", sam_lang, split="train", streaming=True)
        count = 0
        for item in sam:
            en_text = item['en'].replace('\n', ' ').strip()
            tgt_text = item[sam_lang].replace('\n', ' ').strip()
            if en_text and tgt_text:
                en_lines.append(f"<{tgt_lang_code}> " + en_text)
                if tgt_lang_code == 'hi':
                    hi_lines.append(tgt_text)
                    te_lines.append("")
                else:
                    hi_lines.append("")
                    te_lines.append(tgt_text)
                count += 1
                if count >= 200000:  # Take 200k from Samanantar
                    break
    except Exception as e:
        print(f"Failed Samanantar {sam_lang}: {e}")
        
    return en_lines, hi_lines, te_lines

def process_val(opus_lang, tgt_lang_code):
    en_lines = []
    hi_lines = []
    te_lines = []
    try:
        print(f"Loading opus100 en-{opus_lang} (validation)...")
        opus = load_dataset("opus100", f"en-{opus_lang}", split="validation", streaming=True)
        count = 0
        for item in opus:
            tr = item['translation']
            en_text = tr['en'].replace('\n', ' ').strip()
            tgt_text = tr[opus_lang].replace('\n', ' ').strip()
            if en_text and tgt_text:
                en_lines.append(f"<{tgt_lang_code}> " + en_text)
                if tgt_lang_code == 'hi':
                    hi_lines.append(tgt_text)
                    te_lines.append("")
                else:
                    hi_lines.append("")
                    te_lines.append(tgt_text)
                count += 1
                if count >= 2000:
                    break
    except Exception as e:
        print(f"Failed OPUS100 validation {opus_lang}: {e}")
    return en_lines, hi_lines, te_lines


def main():
    # TRAIN DATA
    en_hi, hi_hi, te_hi = process_and_save("hi", "hi", "hi")
    en_te, hi_te, te_te = process_and_save("te", "te", "te")
    
    train_en = en_hi + en_te
    train_hi = hi_hi + hi_te
    train_te = te_hi + te_te
    
    with open(os.path.join(DATA_DIR, "train.en"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_en) + "\n")
    with open(os.path.join(DATA_DIR, "train.hi"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_hi) + "\n")
    with open(os.path.join(DATA_DIR, "train.te"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_te) + "\n")
        
    print(f"Wrote {len(train_en)} training records.")

    # VAL DATA
    val_en_hi, val_hi_hi, val_te_hi = process_val("hi", "hi")
    val_en_te, val_hi_te, val_te_te = process_val("te", "te")
    
    val_en = val_en_hi + val_en_te
    val_hi = val_hi_hi + val_hi_te
    val_te = val_te_hi + val_te_te
    
    with open(os.path.join(DATA_DIR, "valid.en"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_en) + "\n")
    with open(os.path.join(DATA_DIR, "valid.hi"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_hi) + "\n")
    with open(os.path.join(DATA_DIR, "valid.te"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_te) + "\n")
        
    print(f"Wrote {len(val_en)} validation records.")

if __name__ == "__main__":
    main()
