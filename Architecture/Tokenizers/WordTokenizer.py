import json

class Tokenizer():
    def __init__(self, vocabulary = None, vocabulary_limit = -1):
        if vocabulary == None:
            self.vocabulary = []
            self.vocabulary.append("<PAD>")
            self.vocabulary.append("<UNK>")
        else:
            self.vocabulary = list(vocabulary)
            if "<PAD>" not in self.vocabulary:
                self.vocabulary.append("<PAD>")
            if "<UNK>" not in self.vocabulary:
                self.vocabulary.append("<UNK>")
        self.token_to_id = {token: index for index, token in enumerate(self.vocabulary)}
        self.punctuation = [".", "!", "?", ",", ";"]
        self.sentence_end = [".", "!", "?"]
        if 0 < vocabulary_limit < 2:
            raise ValueError("Vocabulary limit must accommodate <PAD> and <UNK>.")
        self.vocabulary_limit = vocabulary_limit
        self.frozen_vocabulary = False
        self.word_frequency = {}
    def record_word_occurrence(self, word):
        self.word_frequency[word] = self.word_frequency.get(word, 0) + 1
        return
    def save(self, path):
        data = {
            "vocabulary": self.vocabulary,
            "vocabulary_limit": self.vocabulary_limit,
        }

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        tokenizer = cls(
            vocabulary=data["vocabulary"],
            vocabulary_limit=data["vocabulary_limit"],
        )
        tokenizer.freeze_vocabulary()
        return tokenizer
    def freeze_vocabulary(self, reverse = False):
        if not reverse:
            self.frozen_vocabulary = True
        else:
            self.frozen_vocabulary = False
        return
    def obtain_token(self, input):
        if not self.frozen_vocabulary and input not in ("<PAD>", "<UNK>"):
            # Count every occurrence, even after the provisional vocabulary is full.
            self.record_word_occurrence(input)
        if input not in self.token_to_id:
            if not self.frozen_vocabulary and (
                self.vocabulary_limit <= 0 or len(self.vocabulary) < self.vocabulary_limit
            ):
                self.token_to_id[input] = len(self.vocabulary)
                self.vocabulary.append(input)
            else:
                input = "<UNK>"
        return self.token_to_id[input]
    def obtain_word(self, input):
        if 0 <= input < len(self.vocabulary):
            return self.vocabulary[input]
        else:
            return "<UNK>"
    def encode(self, tokens):
        token_ids = []
        for token in tokens:
            token_ids.append(self.obtain_token(token))
        return token_ids
    def decode(self, token_ids):
        tokens = []
        for token_id in token_ids:
            tokens.append(self.obtain_word(token_id))
        return tokens
    def prepare_input(self, input):
        assert(type(input) == str)
        lowercase = input.lower()
        space_padded = lowercase
        for char in self.punctuation:
            space_padded = space_padded.replace(char, " " + char + " ")
        tokens = space_padded.split()
        return tokens
    def fit(self):
        """Select frequent training words; alphabetical ties make IDs reproducible.

        IDs returned while collecting counts are provisional. Encode model inputs
        only after fit() and freeze_vocabulary(), as the training loop does.
        Nonpositive limits retain every observed word.
        """
        if self.frozen_vocabulary:
            return
        words = sorted(self.word_frequency, key=lambda word: (-self.word_frequency[word], word))
        if self.vocabulary_limit > 0:
            words = words[:self.vocabulary_limit - 2]
        self.vocabulary = ["<PAD>", "<UNK>"] + words
        self.token_to_id = {token: index for index, token in enumerate(self.vocabulary)}
        return
    def construct_output(self, tokens):
        sentence_start = True
        output = ''
        for token in tokens:
            if sentence_start:
                token = token.capitalize()
                sentence_start = False
            if token in self.punctuation:
                output = output.rstrip(" ")
            if token in self.sentence_end:
                sentence_start = True
            output += token
            output += ' '
        return output
def main():
    text = "Natural language processing is fun. Natural language models use tokens!"
    tok = Tokenizer()
    tokens = tok.prepare_input(text)
    tok.encode(tokens)  # Collect training word counts.
    tok.fit()
    tok.freeze_vocabulary()
    token_ids = tok.encode(tokens)
    output_tokens = tok.decode(token_ids)
    output_text = tok.construct_output(output_tokens)
    print(f"Token list: {tokens}")
    print(f"Vocabulary: {tok.vocabulary}")
    print(f"Encoded id's list: {token_ids}")
    print(f"Decoded text: {output_text}")

if __name__ == '__main__':
    main()