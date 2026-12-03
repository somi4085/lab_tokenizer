
class TokenizerUtils:
  
    def truncate(self,token_ids,max_length):
        if  max_length <= 0:
            raise ValueError("max_lenght must be greater than 0")
        if len(token_ids) > max_length:
            return token_ids[:max_length]

        return token_ids

    def pad(self,token_ids,max_length,pad_token_id):
        current_length = len(token_ids)
        if current_length < max_length:
            padding_count = max_length - current_length

            padded_tokens = token_ids.copy()
            padded_tokens.extend([pad_token_id]* padding_count)

            return padded_tokens
        return token_ids

    def create_attention_mask(self, token_ids, pad_token_id):
        attention_mask = []
        for token in token_ids:
            if token == pad_token_id:
                attention_mask.append(0)
            else:
                attention_mask.append(1)

        return attention_mask

    def prepare_sequence(self,token_ids,max_length,pad_token_id):
        truncated_tokens = self.truncate(token_ids, max_length)

        padded_token = self.pad(truncated_tokens,max_length,pad_token_id)

        return padded_token

    def batch_encode(self,texts,tokenizer,max_length,pad_token_id):
        batch_token_ids = []
        for text in texts:
            token_ids = tokenizer.encode(text)
            prepared_sequence = self.prepare_sequence(token_ids, max_length,pad_token_id)
            batch_token_ids.append(prepared_sequence)

        return batch_token_ids

    def batch_attention_masks(self, batch_token_ids,pad_token_id):
        batch_masks = []
        for batch_token_id in batch_token_ids:
            mask = self.create_attention_mask(batch_token_id, pad_token_id)
            batch_masks.append(mask)

        return batch_masks

    def batch_encode_with_attention_mask(self, texts,tokenizer,max_length, pad_token_id):
        batch_token_ids = self.batch_encode(texts,tokenizer,max_length,pad_token_id)

        batch_mask = self.batch_attention_masks(batch_token_ids, pad_token_id)

        return {
            "input_ids":batch_token_ids,
            "attention_mask":batch_mask
        } 

    

