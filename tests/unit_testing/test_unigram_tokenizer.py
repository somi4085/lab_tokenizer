
import math
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.unigram_tokenizer import UnigramTokenizer


@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()
    tokenizer = UnigramTokenizer(vocab)
    tokenizer.train("playing played player playing")
    return tokenizer


def test_get_word_frequency(tokenizer):
    assert tokenizer.word_freq == {
        "playing": 2,
        "played": 1,
        "player": 1
    }


def test_initialize_vocabulary(tokenizer):
    result = tokenizer.initialize_vocabulary()

    assert "playing" in result
    assert "play" in result
    assert "ing" in result


def test_initialize_token_scores(tokenizer):
    candidates = tokenizer.initialize_vocabulary()
    scores = tokenizer.initialize_token_scores(candidates)

    assert isinstance(scores, dict)
    assert len(scores) > 0

    for score in scores.values():
        assert isinstance(score, float)
        assert score <= 0


def test_get_word_segmentations(tokenizer):
    candidates = {"play", "playing", "ing", "played"}

    result = tokenizer.get_word_segmentations(
        "playing", candidates
    )

    assert ["playing"] in result
    assert ["play", "ing"] in result


def test_calculate_segmentation_score(tokenizer):
    tokenizer.token_scores = {
        "play": math.log(0.5),
        "ing": math.log(0.3)
    }

    result = tokenizer.calculate_segmentation_score(
        ["play", "ing"]
    )

    assert result == pytest.approx(
        math.log(0.5) + math.log(0.3)
    )


def test_calculate_invalid_segmentation_score(tokenizer):
    tokenizer.token_scores = {"play": math.log(0.5)}

    result = tokenizer.calculate_segmentation_score(
        ["unknown"]
    )

    assert result == float("-inf")


def test_get_best_segmentation(tokenizer):
    tokenizer.token_scores = {
        "playing": math.log(0.8),
        "play": math.log(0.5),
        "ing": math.log(0.3)
    }

    segmentations = [
        ["playing"],
        ["play", "ing"]
    ]

    result = tokenizer.get_best_segmentation(segmentations)

    assert result == ["playing"]


def test_get_best_segmentation_empty(tokenizer):
    assert tokenizer.get_best_segmentation([]) is None


def test_train(tokenizer):
    assert len(tokenizer.token_scores) > 0

    for token in tokenizer.token_scores:
        assert tokenizer.vocab.get_token_id(token) is not None


def test_encode_normal_text(tokenizer):
    result = tokenizer.encode("playing")

    assert isinstance(result, list)
    assert len(result) > 0


def test_encode_empty_string(tokenizer):
    assert tokenizer.encode("") == []


def test_encode_unknown_word(tokenizer):
    result = tokenizer.encode("xyz")

    assert result == [
        tokenizer.vocab.get_special_token_id("UNK")
    ]


def test_decode_normal_text(tokenizer):
    text = "playing"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_decode_round_trip(tokenizer):
    text = "playing played player"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_decode_unknown_token_id(tokenizer):
    unk_id = tokenizer.vocab.get_special_token_id("UNK")
    unk_token = tokenizer.vocab.get_id_token(unk_id)

    assert tokenizer.decode([-999]) == unk_token


def test_batch_encode(tokenizer):
    result = tokenizer.encode_batch(
        ["playing", "played"],
        max_length=10
    )

    assert len(result["input_ids"]) == 2
    assert len(result["attention_mask"]) == 2


def test_batch_padding(tokenizer):
    result = tokenizer.encode_batch(
        ["playing", "played"],
        max_length=10
    )

    for sequence in result["input_ids"]:
        assert len(sequence) == 10


def test_batch_truncation(tokenizer):
    result = tokenizer.encode_batch(
        ["playing played player"],
        max_length=2
    )

    assert len(result["input_ids"][0]) == 2


def test_batch_attention_mask(tokenizer):
    result = tokenizer.encode_batch(
        ["playing", "played"],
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
