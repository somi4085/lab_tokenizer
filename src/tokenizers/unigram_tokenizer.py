import math
from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.tokenizer_utils import TokenizerUtils
class UnigramTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.tokenizer_utils = TokenizerUtils()
        self.word_freq = {}
        self.token_scores = {}

    def get_word_frequency(self, text):
        words = text.split()

        for word in words:
            if word in self.word_freq:
                self.word_freq[word] += 1
            else:
                self.word_freq[word] = 1

        return self.word_freq

    def initialize_vocabulary(self):
        candidate_tokens = set()
        for word in self.word_freq:
            for start in range(len(word)):
                for end in range(start + 1, len(word) + 1):
                    token = word[start:end]
                    candidate_tokens.add(token)
        return candidate_tokens

    def initialize_token_scores(self,candidate_tokens):
        token_counts = {}
        token_scores = {}
        for token in candidate_tokens:
            count = 0
            for word, frequency in self.word_freq.items():
                for i in range(len(word) - len(token)+1):
                    if word[i:i + len(token)] == token:
                        count += frequency
            token_counts[token] = count


        total_count = sum(token_counts.values())

        for token, count in token_counts.items():
            probablity = count / total_count
            token_scores[token] = math.log(probablity)

        self.token_scores = token_scores

        return self.token_scores

    def get_word_segmentations(self, word, candidate_tokens):
        memo = {}

        position_counts = {}
        cache_hits = 0

        def generate(position):
            nonlocal cache_hits

            position_counts[position] = position_counts.get(position, 0) + 1

            # Check whether result is already calculated
            if position in memo:
                cache_hits += 1
                return memo[position]

            # Base case: reached end of word
            if position == len(word):
                return [[]]

            segmentations = []

            for token in candidate_tokens:
                if word.startswith(token, position):

                    remaining_segmentations = generate(
                        position + len(token)
                    )

                    for remaining in remaining_segmentations:
                        segmentations.append([token] + remaining)

            # Store calculated result
            memo[position] = segmentations

            return segmentations

        result = generate(0)

        print(f"\nWord: {word}")
        print("Total recursive calls:", sum(position_counts.values()))
        print("Unique positions calculated:", len(memo) + 1)
        print("Cache hits:", cache_hits)

        return result

    def calculate_segmentation_score(self,segmentations):
        total_score = 0.0

        for token in segmentations:
            if token not in self.token_scores:
                return float("-inf")
            total_score += self.token_scores[token]

        return total_score

    def get_best_segmentation(self,segmentations):
        best_segmentations = None
        best_score = float("-inf")

        for segmentation in segmentations:
            score = self.calculate_segmentation_score(segmentation)

            if score > best_score:
                best_score = score
                best_segmentations = segmentation

        return best_segmentations

    def train(self, text):
        self.get_word_frequency(text)
        candidate_tokens = self.initialize_vocabulary()
        self.initialize_token_scores(candidate_tokens)
        for token in candidate_tokens:
            self.vocab.add_token(token)
        return candidate_tokens
    
    def encode(self,text):
        token_ids = []
        words = text.split()
        for word in words:
            segmentation = self.get_word_segmentations(
                word,
                self.token_scores.keys()
            )
            best_segementation = self.get_best_segmentation(segmentation)

            if best_segementation is None:
                token_ids.append(self.vocab.get_special_token_id("UNK"))
                continue

            for token in best_segementation:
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

        return " ".join(tokens)


    def encode_batch(self,texts,max_length):
            return self.tokenizer_utils.batch_encode_with_attention_mask(
                texts=texts,
                tokenizer=self,
                max_length=max_length,
                pad_token_id=self.vocab.get_special_token_id("PAD")
            )

def run_unigram_tokenizer_pipeline(texts):
    vocab = VocabularyManager()
    tokenizer = UnigramTokenizer(vocab)
    tokenizer.train(texts)
    token_ids = tokenizer.encode(texts)
    decoded_text = tokenizer.decode(token_ids)

    print("Original Text:", texts)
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
    texts = "playing played player playing"
    run_unigram_tokenizer_pipeline(texts)

        



        




        