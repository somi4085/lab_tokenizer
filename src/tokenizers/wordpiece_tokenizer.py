
from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.tokenizer_utils import TokenizerUtils

class WordPieceTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.tokenizer_utils = TokenizerUtils()
        self.word_freq = {}
        self.continuation_prefix = "##"
        self.merges = []

    def get_word_frequency(self, text):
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
            characters = list(word)
            tokens = []

            for i, character in enumerate(characters):
                if i == 0:
                    tokens.append(character)
                else:
                    tokens.append(self.continuation_prefix + character)

            word_tokens[word] = tokens

        return word_tokens

    def get_pair_frequency(self, word_tokens):
        pair_freq = {}

        for word, tokens in word_tokens.items():
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_freq[pair] = (
                    pair_freq.get(pair, 0) + self.word_freq[word]
                )

        return pair_freq

    def get_pair_score(self, pair_freq, word_tokens):
        pair_scores = {}
        token_freq = {}

        for word, tokens in word_tokens.items():
            for token in tokens:
                token_freq[token] = (
                    token_freq.get(token, 0) + self.word_freq[word]
                )

        for pair, frequency in pair_freq.items():
            first_token, second_token = pair

            score = frequency / (
                token_freq[first_token] * token_freq[second_token]
            )

            pair_scores[pair] = score

        return pair_scores

    def get_best_pair(self, pair_scores):
        if not pair_scores:
            return None

        return max(pair_scores, key=pair_scores.get)

    def merge_pair(self, word_tokens, pair):
        merged_token = pair[0] + pair[1].replace(
            self.continuation_prefix, "", 1
        )

        updated_tokens = {}

        for word, tokens in word_tokens.items():
            new_tokens = []
            i = 0

            while i < len(tokens):
                if (
                    i < len(tokens) - 1
                    and (tokens[i], tokens[i + 1]) == pair
                ):
                    new_tokens.append(merged_token)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            updated_tokens[word] = new_tokens

        self.merges.append(pair)

        return updated_tokens

    def register_token(self, word_tokens):
        for tokens in word_tokens.values():
            for token in tokens:
                self.vocab.add_token(token)

    def train(self, text, num_merges):
        self.word_freq = {}
        self.merges = []

        self.get_word_frequency(text)
        word_tokens = self.initialize_word_tokens()

        for _ in range(num_merges):
            pair_freq = self.get_pair_frequency(word_tokens)
            pair_scores = self.get_pair_score(
                pair_freq, word_tokens
            )

            best_pair = self.get_best_pair(pair_scores)

            if best_pair is None:
                break

            word_tokens = self.merge_pair(word_tokens, best_pair)

        self.register_token(word_tokens)

        return word_tokens

    def encode(self, text):
        token_ids = []

        for word in text.split():
            characters = list(word)
            tokens = []

            for i, character in enumerate(characters):
                if i == 0:
                    tokens.append(character)
                else:
                    tokens.append(self.continuation_prefix + character)

            for pair in self.merges:
                merged_token = pair[0] + pair[1].replace(
                    self.continuation_prefix, "", 1
                )

                updated_tokens = []
                i = 0

                while i < len(tokens):
                    if (
                        i < len(tokens) - 1
                        and (tokens[i], tokens[i + 1]) == pair
                    ):
                        updated_tokens.append(merged_token)
                        i += 2
                    else:
                        updated_tokens.append(tokens[i])
                        i += 1

                tokens = updated_tokens

            for token in tokens:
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
                token = self.vocab.get_id_token(
                    self.vocab.get_special_token_id("UNK")
                )

            if token.startswith(self.continuation_prefix):
                token = token[len(self.continuation_prefix):]

            tokens.append(token)

        return "".join(tokens)
    def encode_batch(self,texts,max_length):
            return self.tokenizer_utils.batch_encode_with_attention_mask(
                texts=texts,
                tokenizer=self,
                max_length=max_length,
                pad_token_id=self.vocab.get_special_token_id("PAD")
            )


def run_wordpiece_tokenizer_pipeline(text, num_merges):
    vocab = VocabularyManager()
    tokenizer = WordPieceTokenizer(vocab)

    word_tokens = tokenizer.train(text, num_merges)
    token_ids = tokenizer.encode(text)
    decoded_text = tokenizer.decode(token_ids)

    print("Original Text:", text)
    print("Word Frequencies:", tokenizer.word_freq)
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
    text = "playing played playing player"
    run_wordpiece_tokenizer_pipeline(text, num_merges=5)
