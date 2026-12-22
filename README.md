# Attentive Chess: What elo can a transformer model hit?

A transformer model written from scratch to play Chess ♟️

This repository holds a spirited recreation of the following paper: [Grandmaster-Level Chess Without Search (Ruoss et al. 2024)](https://arxiv.org/abs/2402.04494). I referenced the associated [google-deepmind/searchless_chess](https://github.com/google-deepmind/searchless_chess) repository, and I'm using their provided dataset.

To practice the skill of implementing models from research papers, there is **no AI output** in this repository. Everything written is my own, although I've used models for planning and conceptual help.

**Note:** This README is still a draft, and I'm using it to keep notes as I work through the project.

## Current progress

- [x] Read through and took notes on paper
- [x] Wrote initial PyTorch Transformer architecture
- [x] Followed paper/repo to add specific design decisions (SwiGLU, MLP, hyperparams, etc.), test in `scratch.ipynb`
- [x] Wrote small script to inspect ChessBench record and try DeepMind's bagz reader
- [x] Write tokenizer (fen string serialization, action move hashmap), test in `tokenizer.ipynb`
- [x] Small training + overfitting test in notebook (`train.ipynb`)
- [ ] Dataset class in `dataset.py`
- [ ] Start `train.py` -- integrate dataset into torch DataLoader

## Dataset

The training dataset comes from [Google DeepMind's searchless-chess](https://github.com/google-deepmind/searchless_chess) repository, using their Action-Value approach (of the three predictors) sourced from Lichess/Stockfish16. For now, I'm only using their 1.2 GB partial training data and test data.

The data contains [FEN records](https://en.wikipedia.org/wiki/Forsyth%E2%80%93Edwards_Notation#Definition) (which express the state of the board using six fields), candidate moves, and Stockfish's estimate winrate for that move.

## Model

The model evaluates the probability of a winrate occurring when performing a legal move $\alpha$ on a Chess board with state $s$. Expressed mathematically (where $z$ represents the bin associated with that probability):

$$f_\theta(s,a)\rightarrow P_\theta(z\mid s,a)$$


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
- $s =$ `'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'` (empty board)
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

To convert a state $s$ into a token,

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



## Resources

- https://arxiv.org/pdf/2402.04494v1
- https://github.com/google-deepmind/searchless_chess
- https://en.wikipedia.org/wiki/Universal_Chess_Interface
- https://chessprogramming.org/Algebraic_Chess_Notation
