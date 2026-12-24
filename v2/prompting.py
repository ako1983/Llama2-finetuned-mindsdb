"""One prompt format, shared by training and evaluation. v1 trained on
"Question: ... Answer: ..." but asked questions without it; importing the same
function in both places makes that mistake impossible."""

SYSTEM = "You write MindsDB SQL. Reply with one SQL statement and nothing else."

# Used only for the "just write a better prompt" baseline in evaluate.py.
CHEAT_SHEET = SYSTEM + """

Syntax examples:

CREATE DATABASE my_db
WITH ENGINE = 'some_engine',
PARAMETERS = {
    "user": "me",
    "port": 1234
};

CREATE ML_ENGINE my_engine
FROM some_handler
USING
    some_api_key = 'abc';

CREATE MODEL my_model
PREDICT answer
USING
    engine = 'my_engine',
    max_tokens = 100;"""


def chat_prompt(tokenizer, question, system=SYSTEM):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True)
