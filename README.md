# Train, battle, and visualize a Transformer Chess engine

A transformer model written from scratch to play Chess, with a frontend to battle it! ♟️

This repository holds a spirited recreation of the following paper: [Grandmaster-Level Chess Without Search (Ruoss et al. 2024)](https://arxiv.org/abs/2402.04494). I referenced the associated [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess) repository, and I'm using their provided dataset.

To practice the skill of implementing models from research papers, there is nearly **zero AI output** in this repository. Mostly everything written is my own, although I've used models sparsely for conceptual help and occasional bugfixes/refinement.

![](./images/preview.png)

**Note:** This README is still a draft, and I'm using it to keep notes as I work through the project.

## Current progress

- [x] Read through and took notes on paper
- [x] Write initial PyTorch Transformer architecture
- [x] Follow paper/repo to add specific design decisions (SwiGLU, MLP, hyperparams, etc.), test in `scratch.ipynb`
- [x] Write small script to inspect ChessBench record and try DeepMind's bagz reader
- [x] Write tokenizer (fen string serialization, action move hashmap), test in `tokenizer.ipynb`
- [x] Small training + overfitting test in notebook (`train.ipynb`)
- [x] Dataset class in `dataset.py` to be used by torch DataLoader
- [x] Rewrite `train.py` -- integrate dataset into torch DataLoader, modular training config, checkpoints
- [x] Create `engine.py` -- use checkpoint to build model and offer methods to (1) analyze legal move probabilities on a board, and (2) sample from that distribution
- [x] Small `eval.py` to evaluate given checkpoint on test data and compare with Stockfish
- [x] Make `play.py` to launch basic Flask instance with interactive Chess board
- [x] Refine frontend a bit, print diagnostic information, allow for promotions, display material status
- [x] Start visualization

## Visualization

The `visualize.py` wrapper hooks into Torch and offers state information, which the `play.py` Flask server then passes to the `index.html` page. The following stages are visualized by the engine after aggregating all legal moves to be evaluated:

1. Tokenized input: `[B,T]`
2. Embeddings: `[B,T,C]`
3. Each block: `[B,T,C]`
4. Logits: `[B,T,K]`
5. Probabilities: `[B,K]` (last T idx for each B)
6. Output Scores: `[B]` (pure probability score)

I'm currently planning to have the following visualization rules:
- for tensors of $\dim \le 2$, use a one-color heatmap
- for tensors of $\dim > 2$, I plan to serialize the additional components into a more expressive `(r,g,b)` pair. There will likely only be 1 dimension (the `C` or `K` vectors above) to do this for.

## Models

### ~400K Param Model (Reference Comparison) (`634e4`)

This is a very small model using my transformer architecture that trains in 5-10 minutes. I'm using it primarily to establish a baseline for comparison.

<details>
<summary>Full run information</summary>

```
[model]
  parameter count: 405632
  embed_dim: 64
  num_layers: 4
  num_heads: 8
  num_bins: 128
  num_embed: 79
  vocab_size: 1999
  widening_factor: 4

[datasets]
  loaded train data (37922778 records, 2 shards)
  loaded val data   (2048 records)

[train]
  run_tag: 634e4
  seed: 42
  batch_size: 128
  val_size: 2048
  max_steps: 5000
  log_interval: 100
  checkpoint_interval: 5000
  learning_rate: 0.0001
  device: mps
  log: logs/634e4.csv

```

</details>

![](./plots/634e4.svg)

| Metric | Result |
| --- | --- |
| test loss | 4.46725893 |
| action accuracy | 9.40% |


### ~2.39M Param Model (`5fbe2`)

After experimenting with smaller runs to ensure training was stable, I trained a 2.39M param model. Training took around ~12 hours on an M1 Pro using MPS.

<details>
<summary>Full run information</summary>

```
[model]
parameter count: 2388096
embed_dim: 128
num_layers: 8
num_heads: 8
num_bins: 128
num_embed: 79
vocab_size: 1999
widening_factor: 4

[datasets]
loaded train data (37922778 records, 2 shards)
loaded val data   (2048 records)

[train]
run_tag: 5fbe2
seed: 42
batch_size: 128
val_size: 2048
max_steps: 250000
log_interval: 250
checkpoint_interval: 5000
learning_rate: 0.0001
device: mps
log: logs/5fbe2.csv
```

</details>

![](./plots/5fbe2.svg)

| Metric | Result |
| --- | --- |
| test loss | 3.26473856 |
| action accuracy | 28.68% |

The action accuracy (evaluation relative to Stockfish's choice) actually increased dramatically relative to the smaller model reference!


## Dataset

The training dataset comes from [Google DeepMind's searchless-chess](https://github.com/google-deepmind/searchless_chess) repository, using their Action-Value approach (of the three predictors) sourced from Lichess/Stockfish16. For now, I'm only using two shards of their training data and their test data:

```
data/
    action_value_data.bag                # test data
    action_value-00000-of-02148_data.bag # shard 0
    action_value-00001-of-02148_data.bag # shard 1
```

The data contains [FEN records](https://en.wikipedia.org/wiki/Forsyth%E2%80%93Edwards_Notation#Definition) (which express the state of the board using six fields), candidate moves, and Stockfish's estimate winrate for that move.

## Model

The model evaluates the probability of a winrate occurring when performing a legal move $\alpha$ on a Chess board with state $s$. Expressed mathematically (where $z$ represents the bin associated with that probability):

$$f_\theta(s,a)\rightarrow P_\theta(z\mid s,a)$$

In "simple terms", the model transforms a board's current state and target action, and outputs a 128-dimensional tensor where each index represents the probability of the winrate associated with that index bin occurring (for example, index 64 would contain the probability of a ~50% winrate).


**Input**

The model expects a 79 length sequence of token IDs, with the following components and associated lengths:

```
[ BOS(1) ][ FEN(77) ][ ACTION(1) ] 
```

where:
- `BOS` is the Beginning of Sequence token 
- `FEN` is a serialized FEN-string depicting a valid Chess board
- `ACTION` is a legal action (representing a move) to be evaluated by the model

**Output**

The model outputs a $K=128$ length probability vector, where each component represents the predicted probability of that move falling into that win-percentage class. See **Value binning** in the DeepMind paper for a more detailed explanation.


## Tokenizer

The data inputted to our model consists of two parts which are both strings: 
- $s$: FEN state of the board
- $\alpha$: action to be evaluated 

An example of a state and action is:
- $s =$ `'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'` (starting board)
- $a =$ `'e2e4'`

Some other example FEN strings from the training data:
```
4r1k1/1p3pp1/p1p3rp/P1Qnq3/1PB5/4P3/5PPP/3R1RK1 b - - 5 27
4r1k1/6p1/pp4Pp/2pb4/5R2/3P4/PPK5/5R2 w - - 1 30
r2r2k1/1p3Rpp/p7/6q1/P1Q5/8/2P3PP/5R1K b - - 2 27
```

The `tokenizer.py` file tokenizes a string $(s,a)$ into a 79 length sequence vector.

**Actions**

To convert an action $a$ into a token, I followed DeepMind's approach of building a 1968-length bi-directional mapping of actions to IDs. 

**State**

To convert a board state $s$ into tokens, I serialized the FEN string (using the same vocabulary as DeepMind). Due to my personal implementation, there may be certain differences in the tokenized FEN. 

## Evaluation

I composed a small script (`eval.py`) which loads a model from a given checkpoint and computes two metrics: test data loss and the percentage of test positions where the model selects one of Stockfish's highest-scored moves.

**Example usage:**

```
(.venv) $ python -m src.attentive_chess.eval --from ./checkpoints/5fbe2_step_250000.pt
[model]
  parameter count: 2388096
  embed_dim: 128
  num_layers: 8
  num_heads: 8
  num_bins: 128
  num_embed: 79
  vocab_size: 1999
  widening_factor: 4

[training]
  step: 250000

[eval]
  device: mps
  test data: 14362 batches, 1838218 records

100%|██████████████████████████████| 14362/14362 [09:42<00:00, 24.64it/s]
  test loss: 3.26473856
  action accuracy: 28.68%
```

## My notes on *Grandmaster-Level Chess Without Search* (sorry, it's messy)

- released feb 2024
- 270m transformer supervised learning
- lichess blitz 2895
- hypothesis: *is it possible to use supervised learning to obtain a chess policy that generalizes well and thus leads to strong play without explicit search?*
- lichess action-values (board states labeled my win%?), stockfish 16 state-values derive win%
- dataset
    - downloaded 10M games from lichess
    - numerical model
	    - $s$ = all board states
	    - $V^{SF}(s)$ = state-value estimation for each state, win percentage
		    - from Stockfish 16, time limit 50ms unbounded depth/lvl
		    - sigmoid? from lichess, $[0,100] \%$ 
		- $Q^{SF}(s,a)$ = action-value estimation for legal moves $\forall a \in \mathcal{A}_{legal}(s)$ 
			- also time limit 50ms unbounded depth/lvl
		- best action $= a^{\mathrm{SF}}(s) = \underset{a \in \mathcal{A}_{\mathrm{legal}}(s)}{\arg\max} Q^{\mathrm{SF}}(s,a).$
	- largest training set based on 10M games
		- each game is a sequence of multiple states
		- $\approx$ 530M state-value estimates 
			- so each game provided around 53 states
		- 15.32B action-value estimates
			- scored potential "action" i.e. moves
		- test dataset: 1k games from a different month, has 14% overlap with training set (popular positions)
- binning
	- divide winrate bins into $K=128$ bins
		- $[0,100] \rightarrow [0, 128]$ "128 probabilities"
- model
	- decoder-only transformer, largest is 270M params
	- parametrize a discrete probability distribution 
	- model outputs log probabilities
	- context size
		- 79 for action-value prediction
		- 78 for state-value prediction and behavioral cloning
	- output size is $K$ (number of bins)
	- learned positional encodings as length of input sequence is constant
- tokenization
	- state $s$ encoded as FEN string, 77 chars, where ASCII code of each char is one token
	- FEN string contains:
		- description of all pieces on board
		- whose turn it is
		- castling availability
		- potential en passant target
		- half-move clock
		- full-move counter
- training protocol
	- trained by minimizing cross-entropy loss (log-loss)
	- mini-batch based SGD using adam
	- 10M steps
	- target labels
		- state/action-value prediction: bin indices
		- behavioral cloning: action indices
- prediction
	- **(AV) action-value prediction** (i'll focus on this)
		- input: chess position $s$, legal move $a$ 
		- target: bin $\#$ 
	- (SV) state-value prediction
		- input: chess position $s$ 
		- target: bin $\#$ 
	- (BC) behavioral cloning



## Citations

- https://arxiv.org/pdf/2402.04494v1
- https://github.com/google-deepmind/searchless_chess
