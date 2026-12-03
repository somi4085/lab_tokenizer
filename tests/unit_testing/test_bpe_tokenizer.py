
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.bpe_tokenizer import BPETokenizer


@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()
    tokenizer = BPETokenizer(vocab)
    tokenizer.train("low lowest lower", num_merges=5)
    return tokenizer


def test_get_word_frequency(tokenizer):
    assert tokenizer.word_freq == {
        "low": 1,
        "lowest": 1,
        "lower": 1
    }


def test_initialize_word_tokens(tokenizer):
    result = tokenizer.initialize_word_tokens()

    assert result["low"] == list("low")
    assert result["lowest"] == list("lowest")


def test_get_pair_frequency(tokenizer):
    word_tokens = {"low": list("low")}

    result = tokenizer.get_pair_frequency(word_tokens)

    assert result[("l", "o")] == 1
    assert result[("o", "w")] == 1


def test_get_most_frequent_pair(tokenizer):
    pair_freq = {
        ("l", "o"): 3,
        ("o", "w"): 5
    }

    assert tokenizer.get_most_frequent_pair(pair_freq) == ("o", "w")


def test_get_most_frequent_pair_empty(tokenizer):
    assert tokenizer.get_most_frequent_pair({}) is None


def test_merge_pair(tokenizer):
    word_tokens = {"low": list("low")}

    result = tokenizer.merge_pair(word_tokens, ("l", "o"))

    assert result["low"] == ["lo", "w"]
    assert ("l", "o") in tokenizer.merges


def test_train(tokenizer):
    assert len(tokenizer.merges) <= 5
    assert isinstance(tokenizer.word_freq, dict)
    assert isinstance(tokenizer.vocab.get_vocab_size(), int)


def test_encode_normal_text(tokenizer):
    result = tokenizer.encode("lowest")

    assert isinstance(result, list)
    assert len(result) > 0


def test_decode_normal_text(tokenizer):
    text = "lowest"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_empty_string(tokenizer):
    assert tokenizer.encode("") == []


def test_encode_unknown_character(tokenizer):
    result = tokenizer.encode("@")

    assert tokenizer.vocab.get_special_token_id("UNK") in result


def test_encode_multiple_words(tokenizer):
    result = tokenizer.encode("low lowest lower")

    assert isinstance(result, list)
    assert len(result) > 0


def test_spaces_are_removed(tokenizer):
    text = "low lowest"

    assert tokenizer.decode(tokenizer.encode(text)) == "lowlowest"


def test_batch_encode(tokenizer):
    result = tokenizer.encode_batch(
        ["low", "lowest"],
        max_length=10
    )

    assert len(result["input_ids"]) == 2
    assert len(result["attention_mask"]) == 2


def test_batch_padding(tokenizer):
    result = tokenizer.encode_batch(
        ["low", "lowest"],
        max_length=10
    )

    for sequence in result["input_ids"]:
        assert len(sequence) == 10


def test_batch_truncation(tokenizer):
    result = tokenizer.encode_batch(
        ["lowest"],
        max_length=2
    )

    assert len(result["input_ids"][0]) == 2


def test_batch_attention_mask(tokenizer):
    result = tokenizer.encode_batch(
        ["low", "lowest"],
        max_length=10
    )

    pad_id = tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == len(mask)

        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)
