
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.character_tokenizer import CharacterTokenizer
from src.tokenizers.word_tokenizer import WordTokenizer
from src.tokenizers.subword_tokenizer import SubwordTokenizer
from src.tokenizers.bpe_tokenizer import BPETokenizer
from src.tokenizers.wordpiece_tokenizer import WordPieceTokenizer
from src.tokenizers.unigram_tokenizer import UnigramTokenizer

@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()

    for char in "hello world machine learning":
        vocab.add_token(char)

    return CharacterTokenizer(vocab)


def test_character_tokenizer_pipeline(tokenizer):
    text = "hello world"

    # Encoding
    token_ids = tokenizer.encode(text)

    assert isinstance(token_ids, list)
    assert len(token_ids) == len(text)

    # Decoding
    decoded_text = tokenizer.decode(token_ids)

    assert decoded_text == text


def test_character_tokenizer_batch_pipeline(tokenizer):
    texts = ["hello", "world", "machine learning"]

    result = tokenizer.encode_batch(
        texts,
        max_length=20
    )

    input_ids = result["input_ids"]
    attention_masks = result["attention_mask"]

    # Batch size validation
    assert len(input_ids) == len(texts)
    assert len(attention_masks) == len(texts)

    # Sequence length validation
    for sequence, mask in zip(input_ids, attention_masks):
        assert len(sequence) == 20
        assert len(mask) == 20


def test_character_tokenizer_attention_mask(tokenizer):
    texts = ["hi", "hello"]

    result = tokenizer.encode_batch(
        texts,
        max_length=10
    )

    pad_id = tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            if token_id == pad_id:
                assert mask_value == 0
            else:
                assert mask_value == 1


def test_character_tokenizer_truncation(tokenizer):
    text = "hello world"

    result = tokenizer.encode_batch(
        [text],
        max_length=5
    )

    assert len(result["input_ids"][0]) == 5
    assert len(result["attention_mask"][0]) == 5




# Word tokenizer integeration testing

@pytest.fixture
def word_tokenizer():
    vocab = VocabularyManager()

    for word in [
        "hello", "world", "machine", "learning",
        "python", "is", "awesome"
    ]:
        vocab.add_token(word)

    return WordTokenizer(vocab)


def test_word_tokenizer_pipeline(word_tokenizer):
    text = "hello world"

    token_ids = word_tokenizer.encode(text)
    decoded_text = word_tokenizer.decode(token_ids)

    assert isinstance(token_ids, list)
    assert decoded_text == text


def test_word_tokenizer_batch_pipeline(word_tokenizer):
    texts = [
        "hello world",
        "machine learning",
        "python is awesome"
    ]

    result = word_tokenizer.encode_batch(
        texts,
        max_length=10
    )

    assert len(result["input_ids"]) == 3
    assert len(result["attention_mask"]) == 3

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == 10
        assert len(mask) == 10


def test_word_tokenizer_attention_mask(word_tokenizer):
    texts = ["hello", "hello world"]

    result = word_tokenizer.encode_batch(
        texts,
        max_length=5
    )

    pad_id = word_tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)


def test_word_tokenizer_truncation(word_tokenizer):
    result = word_tokenizer.encode_batch(
        ["hello world machine learning"],
        max_length=2
    )

    assert len(result["input_ids"][0]) == 2
    assert len(result["attention_mask"][0]) == 2


# subword tokenizer testing


@pytest.fixture
def subword_tokenizer():
    vocab = VocabularyManager()

    for char in "hello world machine learning python awesome":
        vocab.add_token(char)

    return SubwordTokenizer(vocab)


def test_subword_tokenizer_pipeline(subword_tokenizer):
    text = "hello"

    token_ids = subword_tokenizer.encode(text)
    decoded_text = subword_tokenizer.decode(token_ids)

    assert isinstance(token_ids, list)
    assert decoded_text == text


def test_subword_tokenizer_batch_pipeline(subword_tokenizer):
    texts = ["hello", "world", "machine learning"]

    result = subword_tokenizer.encode_batch(
        texts,
        max_length=20
    )

    assert len(result["input_ids"]) == 3
    assert len(result["attention_mask"]) == 3

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == 20
        assert len(mask) == 20


def test_subword_tokenizer_attention_mask(subword_tokenizer):
    texts = ["hi", "hello"]

    result = subword_tokenizer.encode_batch(
        texts,
        max_length=10
    )

    pad_id = subword_tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)


def test_subword_tokenizer_truncation(subword_tokenizer):
    result = subword_tokenizer.encode_batch(
        ["hello world"],
        max_length=5
    )

    assert len(result["input_ids"][0]) == 5
    assert len(result["attention_mask"][0]) == 5



# bpe tokenizer testing


@pytest.fixture
def bpe_tokenizer():
    vocab = VocabularyManager()
    tokenizer = BPETokenizer(vocab)

    tokenizer.train(
        "hello world machine learning",
        num_merges=10
    )

    return tokenizer


def test_bpe_tokenizer_pipeline(bpe_tokenizer):
    text = "hello"

    token_ids = bpe_tokenizer.encode(text)
    decoded_text = bpe_tokenizer.decode(token_ids)

    assert isinstance(token_ids, list)
    assert decoded_text == text


def test_bpe_tokenizer_batch_pipeline(bpe_tokenizer):
    texts = ["hello", "world", "machine learning"]

    result = bpe_tokenizer.encode_batch(
        texts,
        max_length=20
    )

    assert len(result["input_ids"]) == 3
    assert len(result["attention_mask"]) == 3

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == 20
        assert len(mask) == 20


def test_bpe_tokenizer_attention_mask(bpe_tokenizer):
    texts = ["hi", "hello"]

    result = bpe_tokenizer.encode_batch(
        texts,
        max_length=10
    )

    pad_id = bpe_tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)


def test_bpe_tokenizer_truncation(bpe_tokenizer):
    result = bpe_tokenizer.encode_batch(
        ["hello world machine learning"],
        max_length=5
    )

    assert len(result["input_ids"][0]) == 5
    assert len(result["attention_mask"][0]) == 5


# wordpiece tokenizer testing


@pytest.fixture
def wordpiece_tokenizer():
    vocab = VocabularyManager()
    tokenizer = WordPieceTokenizer(vocab)

    tokenizer.train(
        "playing played playing player hello world machine learning",
        num_merges=10
    )

    return tokenizer


def test_wordpiece_tokenizer_pipeline(wordpiece_tokenizer):
    text = "playing"

    token_ids = wordpiece_tokenizer.encode(text)
    decoded_text = wordpiece_tokenizer.decode(token_ids)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert decoded_text.replace(" ", "") == text


def test_wordpiece_tokenizer_batch_pipeline(wordpiece_tokenizer):
    texts = ["playing", "played", "player"]

    result = wordpiece_tokenizer.encode_batch(
        texts,
        max_length=20
    )

    assert len(result["input_ids"]) == 3
    assert len(result["attention_mask"]) == 3

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == 20
        assert len(mask) == 20


def test_wordpiece_tokenizer_attention_mask(wordpiece_tokenizer):
    texts = ["playing", "played"]

    result = wordpiece_tokenizer.encode_batch(
        texts,
        max_length=15
    )

    pad_id = wordpiece_tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)


def test_wordpiece_tokenizer_truncation(wordpiece_tokenizer):
    result = wordpiece_tokenizer.encode_batch(
        ["playing played player"],
        max_length=5
    )

    assert len(result["input_ids"][0]) == 5
    assert len(result["attention_mask"][0]) == 5


# unigram testing

@pytest.fixture
def wordpiece_tokenizer():
    vocab = VocabularyManager()
    tokenizer = WordPieceTokenizer(vocab)

    tokenizer.train(
        "playing played playing player hello world machine learning",
        num_merges=10
    )

    return tokenizer


def test_wordpiece_tokenizer_pipeline(wordpiece_tokenizer):
    text = "playing"

    token_ids = wordpiece_tokenizer.encode(text)
    decoded_text = wordpiece_tokenizer.decode(token_ids)

    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert decoded_text.replace(" ", "") == text


def test_wordpiece_tokenizer_batch_pipeline(wordpiece_tokenizer):
    texts = ["playing", "played", "player"]

    result = wordpiece_tokenizer.encode_batch(
        texts,
        max_length=20
    )

    assert len(result["input_ids"]) == 3
    assert len(result["attention_mask"]) == 3

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        assert len(sequence) == 20
        assert len(mask) == 20


def test_wordpiece_tokenizer_attention_mask(wordpiece_tokenizer):
    texts = ["playing", "played"]

    result = wordpiece_tokenizer.encode_batch(
        texts,
        max_length=15
    )

    pad_id = wordpiece_tokenizer.vocab.get_special_token_id("PAD")

    for sequence, mask in zip(
        result["input_ids"],
        result["attention_mask"]
    ):
        for token_id, mask_value in zip(sequence, mask):
            assert mask_value == (0 if token_id == pad_id else 1)


def test_wordpiece_tokenizer_truncation(wordpiece_tokenizer):
    result = wordpiece_tokenizer.encode_batch(
        ["playing played player"],
        max_length=5
    )

    assert len(result["input_ids"][0]) == 5
    assert len(result["attention_mask"][0]) == 5
