import gc
import time
import cProfile
import statistics
import tracemalloc
from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.character_tokenizer import CharacterTokenizer
from src.tokenizers.word_tokenizer import WordTokenizer
from src.tokenizers.subword_tokenizer import SubwordTokenizer
from src.tokenizers.bpe_tokenizer import BPETokenizer
from src.tokenizers.wordpiece_tokenizer import WordPieceTokenizer
from src.tokenizers.unigram_tokenizer import UnigramTokenizer


BENCHMARK_CORPUS = [
    "Hello world.",
    "Machine learning is a part of artificial intelligence.",
    "Tokenization converts text into smaller units called tokens.",
    "Natural language processing helps computers understand human language.",
    "Deep learning models use neural networks to learn complex patterns.",
    "Large language models process text using tokenization and transformer architectures.",
    "The model learns from data and predicts the next token based on context.",
    "Python is widely used for machine learning, deep learning, and AI engineering.",
    "Repeated words help us evaluate how efficiently a tokenizer handles frequent patterns.",
    "Efficient tokenization improves language model training and inference performance."
]

def initialize_tokenizers():
    corpus_text = " ".join(BENCHMARK_CORPUS)

    # character tokenizer
    char_vocab = VocabularyManager()
    for char in corpus_text:
        char_vocab.add_token(char)
    character_tokenizer = CharacterTokenizer(char_vocab)

    # word tokenizer
    word_vocab = VocabularyManager()
    for word in corpus_text.split():
        word_vocab.add_token(word)
    word_tokenizer = WordTokenizer(word_vocab)

    #subword tokenizer
    subword_vocab = VocabularyManager()
    for char in corpus_text:
        subword_vocab.add_token(char)
    subword_tokenizer = SubwordTokenizer(subword_vocab)

    #BPE tokenizer
    bpe_vocab = VocabularyManager()
    bpe_tokenizer = BPETokenizer(bpe_vocab)
    bpe_tokenizer.train(corpus_text,num_merges=10)

    # wordpiece tokenizer
    wordpiece_vocab = VocabularyManager()
    wordpiece_tokenizer = WordPieceTokenizer(wordpiece_vocab)
    wordpiece_tokenizer.train(corpus_text,num_merges=10)

    # unigram tokenizer
    unigram_vocab = VocabularyManager()
    unigram_tokenizer = UnigramTokenizer(unigram_vocab)
    unigram_tokenizer.train(corpus_text)

    return {
        "Character": character_tokenizer,
        "Word": word_tokenizer,
        "Subword": subword_tokenizer,
        "BPE": bpe_tokenizer,
        "WordPiece": wordpiece_tokenizer,
        "Unigram": unigram_tokenizer
    }

def benchmark_encoding(tokenizers, iterations=100):

    results = {}

    for name, tokenizer in tokenizers.items():

        latencies = []
        total_start = time.perf_counter()

        for _ in range(iterations):

            for text in BENCHMARK_CORPUS:

                start_time = time.perf_counter()

                tokenizer.encode(text)

                end_time = time.perf_counter()

                latency = (end_time - start_time) * 1000

                latencies.append(latency)

        total_time = time.perf_counter() - total_start

        total_sentences = iterations * len(BENCHMARK_CORPUS)

        results[name] = {
            "total_time_seconds": total_time,
            "average_latency_ms": statistics.mean(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "throughput_sentences_per_second": (
                total_sentences / total_time
            )
        }

    return results




def benchmark_decoding(tokenizers, iterations=100):

    results = {}

    for name, tokenizer in tokenizers.items():

        latencies = []

        # Encoding happens before benchmark timer starts
        encoded_data = [
            tokenizer.encode(text)
            for text in BENCHMARK_CORPUS
        ]

        total_start = time.perf_counter()

        for _ in range(iterations):

            for token_ids in encoded_data:

                start_time = time.perf_counter()

                tokenizer.decode(token_ids)

                end_time = time.perf_counter()

                latency = (end_time - start_time) * 1000

                latencies.append(latency)

        total_time = time.perf_counter() - total_start

        total_sentences = iterations * len(encoded_data)

        results[name] = {
            "total_time_seconds": total_time,
            "average_latency_ms": statistics.mean(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "throughput_sentences_per_second": (
                total_sentences / total_time
            )
        }

    return results



def benchmark_memory(tokenizers):

    results = {}

    for name, tokenizer in tokenizers.items():

        gc.collect()
        tracemalloc.start()

        baseline_memory, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()

        # Encoding
        encoded_data = [
            tokenizer.encode(text)
            for text in BENCHMARK_CORPUS
        ]

        # Decoding
        decoded_data = [
            tokenizer.decode(token_ids)
            for token_ids in encoded_data
        ]

        current_memory, peak_memory = tracemalloc.get_traced_memory()

        results[name] = {
            "current_memory_mb": (
                (current_memory - baseline_memory) / (1024 * 1024)
            ),
            "peak_memory_mb": (
                (peak_memory - baseline_memory) / (1024 * 1024)
            )
        }

        tracemalloc.stop()

        del encoded_data
        del decoded_data

    return results



if __name__ == "__main__":
    tokenizers = initialize_tokenizers()

    # Encoding BENCHMARKING
    # encoding_results = benchmark_encoding(tokenizers,iterations=100)
    # print("ENCODING BENCHMARK RESULTS: ")
    # for name, metrics in encoding_results.items():
    #     print("Tokenizers ")
    #     print(f"Total time: {metrics['total_time_seconds']:.4f} sec")
    #     print(f"Average Latency: {metrics['average_latency_ms']:.4f} ms")
    #     print(f"Min Latency: {metrics['min_latency_ms']:.4f} ms")
    #     print(f"Max Latency: {metrics['max_latency_ms']:.4f} ms")
    #     print(f"Throughput: "f"{metrics['throughput_sentences_per_second']:.2f} sentences/sec"
    #     )

    # # DECODING BENCHMARKING
    # print("DECODING BENCHMARKING")
    # results = benchmark_decoding(tokenizers, iterations=100)
    # for name, metrics in results.items():
    #     print(f"\n{name} Tokenizer")
    #     print(f"Total Time: {metrics['total_time_seconds']:.4f} sec")
    #     print(f"Average Latency: {metrics['average_latency_ms']:.6f} ms")
    #     print(f"Min Latency: {metrics['min_latency_ms']:.6f} ms")
    #     print(f"Max Latency: {metrics['max_latency_ms']:.6f} ms")
    #     print(
    #         f"Throughput: "
    #         f"{metrics['throughput_sentences_per_second']:.2f} sentences/sec"
    #     )

    print("MEMORY BENCHMARK RESULTS")
    memory_results = benchmark_memory(tokenizers)

    for name, metrics in memory_results.items():
        print(f"Current memory: {metrics['current_memory_mb']:.6f} MB")
        print(f"Peak Memory: {metrics['peak_memory_mb']:.6f} MB")