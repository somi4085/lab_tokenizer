
import json

class VocabularyManager:

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}

        self.special_tokens = {
            "PAD": "<PAD>",
            "UNK": "<UNK>",
            "BOS": "<BOS>",
            "EOS": "<EOS>"
        }

        for token in self.special_tokens.values():
            self.add_token(token)

        # It creates a new token id
    def add_token(self, token):
        if token in self.token_to_id:
            return self.token_to_id[token]
        token_id = len(self.token_to_id)
        self.token_to_id[token] = token_id
        self.id_to_token[token_id] = token

        return self.token_to_id

    # retrive existing token 
    def get_token_id(self,token):
        return self.token_to_id.get(token)

    # get exisiting token 
    def get_id_token(self, token_id):
        return self.id_to_token.get(token_id)

    # vocabulary consistent 
    def is_consistent(self):
        if len(self.token_to_id) != len(self.id_to_token):
            return False

        for token, token_id in self.token_to_id.items():

            if self.id_to_token.get(token_id) != token:
                return False

        return True

    # get specail token from id
    def get_special_token_id(self, name):
        if name not in self.special_tokens:
            raise ValueError(f"unknown special token: {name}")

        token = self.special_tokens[name]

        return self.get_token_id(token)

    # get vocab size
    def get_vocab_size(self):
        if len(self.token_to_id) == 0:
            raise ValueError(f"Vocabulary is Empty")
        return len(self.token_to_id)

    # get all token name
    def get_all_token(self):
        names = []
        for name in self.token_to_id.keys():
            names.append(name)

        return names

    # save vocab
    def save_vocab(self, file_path):

        vocab_data = {
            "token_to_id": self.token_to_id,
            "id_to_token": self.id_to_token,
            "special_token": self.special_tokens
        }

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(vocab_data, file, indent=4, ensure_ascii=False)

    # load the vocab

    def load_vocab(self, filepath):
        with open(filepath,"r", encoding="utf-8") as file:
            vocab_data = json.load(filepath)

            self.token_to_id = vocab_data["token_to_id"]
            self.id_to_token = {
                int(token_id): token
                for token_id, token in vocab_data["id_to_token"].items()
            }
            self.special_tokens = vocab_data["special_tokens"]
    