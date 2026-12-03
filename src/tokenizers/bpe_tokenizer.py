from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.tokenizer_utils import TokenizerUtils
class BPETokenizer:
    def __init__(self, vocab):

        self.vocab = vocab
        self.tokenizer_utils = TokenizerUtils()
        self.word_freq = {}
        self.merges = []

    def get_word_frequency(self,text):
        words = text.split()
        for word in words:
            if word in self.word_freq:
                self.word_freq[word] += 1
            else:
                self.word_freq[word] = 1

        return self.word_freq

    def initialize_word_tokens(self):
        word_tokens = {}
        for word in self.word_freq:
            word_tokens[word] = list(word)

        return word_tokens

    def get_pair_frequency(self,word_tokens):
        pair_freq = {}
        for word, characters in word_tokens.items():
            for i in range(len(characters)-1):
                pair = (characters[i], characters[i+1])

                if pair in pair_freq:
                    pair_freq[pair] += self.word_freq[word]
                else:
                    pair_freq[pair] = self.word_freq[word]

        return pair_freq

    def get_most_frequent_pair(self, pair_freq):
        if not  pair_freq:
            return None
        most_frequent_pair = max(pair_freq, key = pair_freq.get)

        return most_frequent_pair

    def merge_pair(self, word_tokens, pair):
        merged_token = "".join(pair)
        updated_tokens = {}

        for word, characters in word_tokens.items():
            new_characters = []
            i = 0
            while i < len(characters):
                if (i < len(characters)-1) and (characters[i], characters[i+1]) == pair:
                    new_characters.append(merged_token)
                    i += 2
                else:
                    new_characters.append(characters[i])
                    i += 1

            updated_tokens[word] = new_characters

        self.merges.append(pair)

        return updated_tokens

    def train(self, text, num_merges):
        self.get_word_frequency(text)

        word_tokens = self.initialize_word_tokens()
        for _ in range(num_merges):
            pair_freq = self.get_pair_frequency(word_tokens)

            best_pair = self.get_most_frequent_pair(pair_freq)

            if best_pair is None:
                break
            word_tokens = self.merge_pair(word_tokens, best_pair)
        self.register_token()

        return word_tokens 

    def register_token(self):
        for word in self.word_freq:
            for character in word:
                self.vocab.add_token(character)

        for pair in self.merges:
            merged_token = "".join(pair)

            self.vocab.add_token(merged_token)

    def encode(self, text):
        token_ids = []
        words = text.split()
        for word in words:
            characters = list(word)

            for pair in self.merges:
                merged_token = "".join(pair)
                updated_tokens = []
                i = 0

                while i < len(characters):
                    if (i < len(characters)-1 ) and (characters[i], characters[i+1]) == pair:
                        updated_tokens.append(merged_token)
                        i += 2
                    else:
                        updated_tokens.append(characters[i])
                        i += 1

                characters = updated_tokens
            for token in characters:
                token_id = self.vocab.get_token_id(token)

                if token_id is None:
                    token_id = self.vocab.get_special_token_id("UNK")
                token_ids.append(token_id)

        return token_ids

    
    def decode(self, token_ids):
        tokens = []

        for token_id in token_ids:
            token = self.vocab.get_id_token(token_id)

            if token is None:
                unk_id = self.vocab.get_special_token_id("UNK")
                token = self.vocab.get_id_token(unk_id)

            tokens.append(token)

        return "".join(tokens)


    def encode_batch(self,texts,max_length):
            return self.tokenizer_utils.batch_encode_with_attention_mask(
                texts=texts,
                tokenizer=self,
                max_length=max_length,
                pad_token_id=self.vocab.get_special_token_id("PAD")
            )

def run_bpe_tokenizer_pipeline(text, num_merges):
    vocab = VocabularyManager()
    tokenizer = BPETokenizer(vocab)
    word_tokens = tokenizer.train(text, num_merges)
    token_ids = tokenizer.encode(text)
    decoded_text = tokenizer.decode(token_ids)
    print("Original Text:", text)
    print("Learned Merge Rules:", tokenizer.merges)
    print("Final Word Tokens:", word_tokens)
    print("Vocabulary Size:", vocab.get_vocab_size())
    print("Encoded Token IDs:", token_ids)
    print("Decoded Text:", decoded_text)
    texts = ["hello somi", "hi", "machine learning"]

    batch_output = tokenizer.encode_batch(
        texts,
        max_length=20
    )

    print("Batch Input IDs:", batch_output["input_ids"])
    print("Attention Masks:", batch_output["attention_mask"])

    return decoded_text

if __name__ == "__main__":
    sample_txt = "low lowest lower"
    run_bpe_tokenizer_pipeline(sample_txt,num_merges=5)



        