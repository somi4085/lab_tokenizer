
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.word_tokenizer import WordTokenizer


@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()

    for word in ["hello", "world", "machine", "learning"]:
        vocab.add_token(word)

    return WordTokenizer(vocab)


def test_encode_normal_text(tokenizer):
    result = tokenizer.encode("hello world")

    assert isinstance(result, list)
    assert len(result) == 2


def test_decode_normal_text(tokenizer):
    text = "hello world"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_empty_string(tokenizer):
    assert tokenizer.encode("") == []


def test_encode_unknown_word(tokenizer):
    result = tokenizer.encode("hello unknown")

    assert tokenizer.vocab.get_special_token_id("UNK") in result


def test_encode_multiple_spaces(tokenizer):
    result = tokenizer.encode("hello   world")

    assert len(result) == 2


def test_encode_unicode(tokenizer):
    result = tokenizer.encode("hello 😊")

    assert isinstance(result, list)
    assert len(result) == 2


def test_encode_decode_round_trip(tokenizer):
    text = "hello machine learning"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_batch_encode(tokenizer):
    texts = ["hello world", "machine learning"]

    result = tokenizer.encode_batch(texts, max_length=5)

    assert len(result["input_ids"]) == 2
    assert len(result["attention_mask"]) == 2


def test_batch_padding(tokenizer):
    result = tokenizer.encode_batch(
        ["hello", "hello world"],
        max_length=5
    )

    for sequence in result["input_ids"]:
        assert len(sequence) == 5


def test_batch_attention_mask(tokenizer):
    result = tokenizer.encode_batch(
        ["hello", "hello world"],
        max_length=5
    )

    pad_id = tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)


def test_batch_truncation(tokenizer):
    result = tokenizer.encode_batch(
        ["hello world machine learning"],
        max_length=2
    )

    assert len(result["input_ids"][0]) == 2
