import io
import cProfile
import pstats
from benchmarking.benchmark_tokenizers import initialize_tokenizers, BENCHMARK_CORPUS

def profile_tokenizer(tokenizer):
    profiler = cProfile.Profile()
    profiler.enable()

    for text in BENCHMARK_CORPUS:
        token_ids = tokenizer.encode(text)
        tokenizer.decode(token_ids)

    profiler.disable()

    output = io.StringIO()

    stats = pstats.Stats(profiler,stream=output)

    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats()

    return output.getvalue()


if __name__ == "__main__":
    tokenizers = initialize_tokenizers()

    for name, tokenizer in tokenizers.items():
        print(F"{name} Tokenizer CPU profile")

        profiling_result = profile_tokenizer(tokenizer)

        print(profiling_result)
