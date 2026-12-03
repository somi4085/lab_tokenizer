
import pytest

from src.vocabulary.vocabulary_manager import VocabularyManager
from src.tokenizers.wordpiece_tokenizer import WordPieceTokenizer


@pytest.fixture
def tokenizer():
    vocab = VocabularyManager()
    tokenizer = WordPieceTokenizer(vocab)
    tokenizer.train("playing played playing player", num_merges=5)
    return tokenizer


def test_get_word_frequency(tokenizer):
    assert tokenizer.word_freq == {
        "playing": 2,
        "played": 1,
        "player": 1
    }


def test_initialize_word_tokens(tokenizer):
    result = tokenizer.initialize_word_tokens()

    assert result["playing"][0] == "p"
    assert result["playing"][1] == "##l"
    assert result["playing"][2] == "##a"


def test_get_pair_frequency(tokenizer):
    word_tokens = {
        "playing": ["p", "##l", "##a"]
    }

    result = tokenizer.get_pair_frequency(word_tokens)

    assert result[("p", "##l")] == 2
    assert result[("##l", "##a")] == 2


def test_get_pair_score(tokenizer):
    word_tokens = {
        "playing": ["p", "##l", "##a"]
    }

    pair_freq = tokenizer.get_pair_frequency(word_tokens)
    result = tokenizer.get_pair_score(pair_freq, word_tokens)

    assert result[("p", "##l")] > 0
    assert result[("##l", "##a")] > 0


def test_get_best_pair(tokenizer):
    scores = {
        ("p", "##l"): 0.5,
        ("##l", "##a"): 0.8
    }

    assert tokenizer.get_best_pair(scores) == ("##l", "##a")


def test_get_best_pair_empty(tokenizer):
    assert tokenizer.get_best_pair({}) is None


def test_merge_pair(tokenizer):
    word_tokens = {
        "playing": ["p", "##l", "##a", "##y"]
    }

    result = tokenizer.merge_pair(
        word_tokens,
        ("p", "##l")
    )

    assert result["playing"] == ["pl", "##a", "##y"]


def test_train(tokenizer):
    assert len(tokenizer.merges) <= 5
    assert isinstance(tokenizer.word_freq, dict)
    assert isinstance(tokenizer.vocab.get_vocab_size(), int)



def test_register_token(tokenizer):
    final_word_tokens = tokenizer.train(
        "playing played playing player",
        num_merges=5
    )

    for tokens in final_word_tokens.values():
        for token in tokens:
            assert tokenizer.vocab.get_token_id(token) is not None



def test_encode_normal_text(tokenizer):
    result = tokenizer.encode("playing")

    assert isinstance(result, list)
    assert len(result) > 0


def test_decode_normal_text(tokenizer):
    text = "playing"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_empty_string(tokenizer):
    assert tokenizer.encode("") == []


def test_encode_unknown_character(tokenizer):
    result = tokenizer.encode("@")

    assert tokenizer.vocab.get_special_token_id("UNK") in result


def test_encode_multiple_words(tokenizer):
    result = tokenizer.encode("playing played")

    assert isinstance(result, list)
    assert len(result) > 0


def test_spaces_are_removed(tokenizer):
    text = "playing played"

    assert tokenizer.decode(tokenizer.encode(text)) == "playingplayed"


def test_encode_decode_round_trip(tokenizer):
    text = "playing played player"

    assert tokenizer.decode(tokenizer.encode(text)) == text.replace(" ", "")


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

    assert all(len(sequence) == 10 for sequence in result["input_ids"])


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
