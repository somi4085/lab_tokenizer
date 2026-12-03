from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.tokenizer_utils import TokenizerUtils
class WordTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.tokenizer_utils = TokenizerUtils()
    def build_vocab(self, text):
        words = text.split()

        for word in words:
            if self.vocab.get_token_id(word) is None:
                self.vocab.add_token(word)

    def encode(self, text):
        token_ids = []
        words = text.split()
        for word in words:
            token_id = self.vocab.get_token_id(word)

            if token_id is None:
                token_id = self.vocab.get_special_token_id("UNK")
            token_ids.append(token_id)

        return token_ids

    def decode(self,token_ids):
        tokens = []

        for token_id in token_ids:
            token = self.vocab.get_id_token(token_id)
            if token is None:
                token = self.vocab.special_tokens("UNK")
            tokens.append(token)

        return " ".join(tokens)

    def encode_batch(self,texts,max_length):
            return self.tokenizer_utils.batch_encode_with_attention_mask(
                texts=texts,
                tokenizer=self,
                max_length=max_length,
                pad_token_id=self.vocab.get_special_token_id("PAD")
            )

def run_word_tokenizer_pipeline(texts):
    vocab = VocabularyManager()
    tokenizer = WordTokenizer(vocab)
    tokenizer.build_vocab(texts)
    token_ids = tokenizer.encode(texts)
    decode_text = tokenizer.decode(token_ids)

    print("Original texts: ",texts)
    print("Vocabulary size: ",vocab.get_vocab_size())
    print("Vocabulary: ", vocab)
    print("Encoded token IDs: ", token_ids)
    print("Decoded text: ", decode_text)
    batch_output = tokenizer.encode_batch(
    texts,
    max_length=20
)

    print("Batch Input IDs:", batch_output["input_ids"])
    print("Attention Masks:", batch_output["attention_mask"])


if __name__ == "__main__":
    text = "Hello World"
    result = run_word_tokenizer_pipeline(text)
    print("Result successful")
