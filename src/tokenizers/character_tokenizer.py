from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.tokenizer_utils import TokenizerUtils

class CharacterTokenizer:
    def __init__(self, vocab):

        self.vocab = vocab
        self.tokenizer_utils = TokenizerUtils()

    def build_vocab(self, text):
        character = list(text)

        for token in character:
            if self.vocab.get_token_id(token) is None:
                self.vocab.add_token(token)
    
    
    def encode(self, text):
        token_ids = []

        for character in text:
            token_id = self.vocab.get_token_id(character)

            if token_id is None:
                token_id = self.vocab.get_special_token_id("UNK")

            token_ids.append(token_id)

        return token_ids


    def decode(self, token_ids):
        tokens = []

        for token_id in token_ids:
            character = self.vocab.get_id_token(token_id)

            if character is None:
                character = self.vocab.special_tokens["UNK"]

            tokens.append(character)

        return "".join(tokens)

    def encode_batch(self,texts,max_length):
        return self.tokenizer_utils.batch_encode_with_attention_mask(
            texts=texts,
            tokenizer=self,
            max_length=max_length,
            pad_token_id=self.vocab.get_special_token_id("PAD")
        )


def run_character_tokenizer_pipeline(texts):
    vocab  =VocabularyManager()
    tokenizer = CharacterTokenizer(vocab)
    tokenizer.build_vocab(texts)
    token_ids = tokenizer.encode(texts)
    decode_text = tokenizer.decode(token_ids)

    print("Original text: ", texts)
    print("Vocaulary: ",vocab.get_all_token())
    print("vocabulary size: ", vocab.get_vocab_size())
    print("Encoded tokens id: ",token_ids)
    print("Decode text: ", decode_text)

    batch_output = tokenizer.encode_batch(
        texts,
        max_length=20
    )

    print("Batch Input IDs:", batch_output["input_ids"])
    print("Attention Masks:", batch_output["attention_mask"])

    return decode_text


if __name__ == "__main__":
    text = "hello somi"
    pipeline = run_character_tokenizer_pipeline(text)





