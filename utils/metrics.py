import sacrebleu

def calculate_bleu(predictions, references):
    """
    Calculate BLEU score using sacreBLEU
    predictions: list of predicted strings
    references: list of reference strings
    """
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return bleu.score
