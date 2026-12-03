from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.tokenizer_utils import TokenizerUtils

class SubwordTokenizer:
    def __init__(self, vocab):
        self.tokenizer_utils = TokenizerUtils() 
        self.vocab = vocab

    def build_vocab(self, text):
        words = text.split()
        for word in words:
            characters = list(word)
            for character in characters:
                if self.vocab.get_id_token(character) is None:
                    self.vocab.add_token(character)

    def encode(self, text):
        token_ids = []
        words = text.split()
        for word in words:
            characters = list(word)
            for character in characters:
                token_id = self.vocab.get_token_id(character)

                if token_id is None:
                    token_id = self.vocab.get_special_token_id("UNK")
                token_ids.append(token_id)

        return token_ids

    
    def decode(self, token_ids):
        tokens = []

        for token_id in token_ids:
            token = self.vocab.get_id_token(token_id)

            if token is None:
                token = self.vocab.get_id_token(
                    self.vocab.get_special_token_id("UNK")
                )

            tokens.append(token)

        return "".join(tokens)



    def encode_batch(self,texts,max_length):
            return self.tokenizer_utils.batch_encode_with_attention_mask(
                texts=texts,
                tokenizer=self,
                max_length=max_length,
                pad_token_id=self.vocab.get_special_token_id("PAD")
            )


def run_subword_tokenizer_pipeline(texts):
    vocab = VocabularyManager()
    tokenizer = SubwordTokenizer(vocab)
    tokenizer.build_vocab(texts)
    token_ids = tokenizer.encode(texts)
    decoded_text = tokenizer.decode(token_ids)

    print("Original text: ", texts)
    print("vocabulary: ",vocab)
    print("vocabulary size: ", vocab.get_vocab_size())
    print("token ids: ", token_ids)
    print("decoded text: ",decoded_text)
    texts = ["hello somi", "hi", "machine learning"]

    batch_output = tokenizer.encode_batch(
        texts,
        max_length=20
    )

    print("Batch Input IDs:", batch_output["input_ids"])
    print("Attention Masks:", batch_output["attention_mask"])


if __name__ == "__main__":
    text = "Cricket is a play game and kavya always playing and her brother also played for out country"
    result = run_subword_tokenizer_pipeline(text)
    print("Result successful")

    
