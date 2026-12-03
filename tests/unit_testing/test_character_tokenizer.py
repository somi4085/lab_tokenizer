
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.character_tokenizer import CharacterTokenizer


@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()
    tokenizer = CharacterTokenizer(vocab)

    for char in "hello world machine learning":
        vocab.add_token(char)
    return CharacterTokenizer(vocab)


def test_encode_normal_text(tokenizer):
    result = tokenizer.encode("hello")

    assert isinstance(result, list)
    assert len(result) == 5


def test_decode_normal_text(tokenizer):
    text = "hello"
    encoded = tokenizer.encode(text)

    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_encode_empty_string(tokenizer):
    result = tokenizer.encode("")

    assert result == []


def test_encode_unknown_character(tokenizer):
    result = tokenizer.encode("hello@")

    assert len(result) == 6
    assert tokenizer.vocab.get_special_token_id("UNK") in result


def test_encode_spaces(tokenizer):
    text = "hello world"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_encode_unicode(tokenizer):
    text = "hello 😊"

    encoded = tokenizer.encode(text)

    assert isinstance(encoded, list)
    assert len(encoded) == len(text)


def test_encode_decode_round_trip(tokenizer):
    text = "hello world"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_batch_encode(tokenizer):
    texts = ["hello", "world", "machine learning"]

    result = tokenizer.encode_batch(texts, max_length=20)

    assert len(result["input_ids"]) == 3
    assert len(result["attention_mask"]) == 3


def test_batch_padding(tokenizer):
    texts = ["hi", "hello"]

    result = tokenizer.encode_batch(texts, max_length=10)

    for sequence in result["input_ids"]:
        assert len(sequence) == 10


def test_batch_attention_mask(tokenizer):
    texts = ["hi", "hello"]

    result = tokenizer.encode_batch(texts, max_length=10)

    pad_id = tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == len(mask)

        for token_id, mask_value in zip(sequence, mask):
            if token_id == pad_id:
                assert mask_value == 0
            else:
                assert mask_value == 1


def test_batch_truncation(tokenizer):
    texts = ["hello world machine learning"]

    result = tokenizer.encode_batch(texts, max_length=5)

    assert len(result["input_ids"][0]) == 5
