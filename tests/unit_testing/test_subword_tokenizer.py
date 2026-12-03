
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.subword_tokenizer import SubwordTokenizer


@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()

    for char in "hello world machine learning":
        vocab.add_token(char)

    return SubwordTokenizer(vocab)


def test_encode_normal_text(tokenizer):
    result = tokenizer.encode("hello")

    assert isinstance(result, list)
    assert len(result) == 5


def test_decode_normal_text(tokenizer):
    text = "hello"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_empty_string(tokenizer):
    assert tokenizer.encode("") == []


def test_encode_unknown_character(tokenizer):
    result = tokenizer.encode("hello@")

    assert tokenizer.vocab.get_special_token_id("UNK") in result


def test_encode_multiple_words(tokenizer):
    result = tokenizer.encode("hello world")

    assert len(result) == 10


def test_spaces_are_removed(tokenizer):
    text = "hello world"

    decoded = tokenizer.decode(tokenizer.encode(text))

    assert decoded == "helloworld"


def test_encode_unicode(tokenizer):
    result = tokenizer.encode("hello 😊")

    assert tokenizer.vocab.get_special_token_id("UNK") in result


def test_batch_encode(tokenizer):
    result = tokenizer.encode_batch(
        ["hello", "world"],
        max_length=10
    )

    assert len(result["input_ids"]) == 2
    assert len(result["attention_mask"]) == 2


def test_batch_padding(tokenizer):
    result = tokenizer.encode_batch(
        ["hi", "hello"],
        max_length=10
    )

    assert all(len(sequence) == 10 for sequence in result["input_ids"])


def test_batch_truncation(tokenizer):
    result = tokenizer.encode_batch(
        ["hello world"],
        max_length=5
    )

    assert len(result["input_ids"][0]) == 5


def test_batch_attention_mask(tokenizer):
    result = tokenizer.encode_batch(
        ["hi", "hello"],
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
