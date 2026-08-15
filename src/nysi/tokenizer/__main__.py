"""
NYSI Tokenizer Demonstration Executable
Run via: `python -m nysi.tokenizer`
"""

from nysi.tokenizer import BPETokenizer


def run_demo() -> None:
    """Runs a transparent demonstration of Byte-Level BPE training, encoding, and decoding process."""
    corpus = "low lower lowest new newer newest"
    print("=" * 60)
    print(" NYSI Phase 1: Byte-Level BPE Tokenizer Demonstration")
    print("=" * 60)
    print(f"Training Corpus:\n  \"{corpus}\"\n")

    tokenizer = BPETokenizer(vocab_size=300)
    merge_history = tokenizer.train(corpus, num_merges=6)

    print(f"Learned Merges ({len(merge_history)} iterations):")
    for idx, (pair, count) in enumerate(merge_history, 1):
        p1_str = pair[0].decode("utf-8", errors="replace")
        p2_str = pair[1].decode("utf-8", errors="replace")
        merged_str = (pair[0] + pair[1]).decode("utf-8", errors="replace")
        print(f"  Step {idx:2d}: '{p1_str}' + '{p2_str}' -> '{merged_str}' (Frequency: {count})")

    print(f"\nFinal Vocabulary Size: {len(tokenizer.vocab)} tokens (4 Special + 256 Base Bytes + {len(tokenizer.merges)} Merges)")
    print("Special Tokens:")
    for st in tokenizer.special_tokens:
        print(f"  {st:7s} -> ID {tokenizer.vocab.get_id(st)}")

    test_sentence = "lowest new lower unknown_word"
    encoded_ids = tokenizer.encode(test_sentence, add_special_tokens=True)
    decoded_text = tokenizer.decode(encoded_ids, skip_special_tokens=True)

    print(f"\nEncoding Test Sentence:\n  \"{test_sentence}\"")
    print(f"Token IDs:\n  {encoded_ids}")
    
    # Inspect subword byte tokens
    tokens: list[str] = []
    for tid in encoded_ids:
        tok = tokenizer.vocab.get_token(tid)
        if isinstance(tok, bytes):
            tokens.append(repr(tok.decode("utf-8", errors="replace")))
        else:
            tokens.append(tok)
    print(f"Subword Tokens:\n  {tokens}")

    print(f"\nDecoded Text (skipping special tokens):\n  \"{decoded_text}\"")

    # Invariant Check
    raw_encoded = tokenizer.encode(test_sentence, add_special_tokens=False)
    raw_decoded = tokenizer.decode(raw_encoded, skip_special_tokens=True)
    is_lossless = raw_decoded == test_sentence
    print(f"\nLossless Invariant Check (decode(encode(text)) == text): {is_lossless}")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
