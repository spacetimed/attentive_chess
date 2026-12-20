from pathlib import Path

from apache_beam import coders

from .utils import bagz

# from searchless_chess/src/bagz.py
CODERS = {
    'fen': coders.StrUtf8Coder(),
    'move': coders.StrUtf8Coder(),
    'count': coders.BigIntegerCoder(),
    'win_prob': coders.FloatCoder(),
}
CODERS['state_value'] = coders.TupleCoder((
    CODERS['fen'],
    CODERS['win_prob'],
))
CODERS['action_value'] = coders.TupleCoder((
    CODERS['fen'],
    CODERS['move'],
    CODERS['win_prob'],
))
CODERS['behavioral_cloning'] = coders.TupleCoder((
    CODERS['fen'],
    CODERS['move'],
))

# load features
repo_root = Path(__file__).resolve().parents[2]
shard_path = repo_root / 'data' / 'action_value-00000-of-02148_data.bag'
reader = bagz.BagFileReader(str(shard_path))
print(len(reader))

# print first 3 fens
for i in range(3):
    fen, move, win_prob = CODERS["action_value"].decode(reader[i])
    print(fen, move, win_prob)
