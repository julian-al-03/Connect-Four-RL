# Speaker notes

Generated from the notes in `presentation.py`. Each numbered entry is one slide, that is, one press of the right arrow; the numbers match the ones on the slides.

## Title

1. My project: training agents for Connect Four with the AlphaZero approach. The agent knows only the rules of the game. Everything else it learns from games against itself. I compare two network architectures in this setup, an MLP and a CNN, but first I'll explain the approach.

## Loop

2. AlphaZero is a loop with two parts. At its centre is a network that looks at a position and suggests moves and how good the position is. Roughly, it is a function from the current position to the move we should make. I'll treat it as a black box for now.
3. First, the network plays games against itself. It does not play its raw suggestions: every move is chosen by a tree search, MCTS, which uses the network to look ahead.
4. Every position of these games becomes a training sample: the position s, the result of the search pi, and the final outcome of the game z.
5. Then the network is trained on this data, and the improved network plays the next games. In theory, better network, better search, better data, better network, and so on.
6. The key ingredient is the search, so let's look at how MCTS works.

## SearchTree

7. The building block of AlphaZero is a network that looks at a position and returns two things: a policy p, a probability for each of the 7 columns, and a value v, how good the position is for the player to move, between -1 and +1. For now the network is a black box. In this example position only three columns are still open, which keeps the pictures small.
8. Important for what follows: p and v are always from the view of the player to move, here yellow. The game is zero-sum, so a value of +0.8 for yellow means -0.8 for red.
9. Instead of trusting the network directly, AlphaZero runs a Monte Carlo tree search. The tree starts with a single node: the current position.
10. Simulation 1, step 2, evaluate. The root has no children yet, so it is the leaf. The network gives the priors for the three moves and v = +0.07 for yellow.
11. Step 3, expand: one child per legal move. Each starts with N = 0 visits, Q = 0 and its prior P from the network.
12. Step 4, back up: the root only counts the visit, N = 1.
13. Simulation 2, step 1, select. For every child of the root we compute the PUCT score: Q is how good the move has looked so far, zero if unvisited; the second term favours moves with a high prior and few visits, and c_puct sets the balance. We follow the highest score.
14. Step 2, evaluate. The selected node is a leaf, so the network evaluates it: v = +0.52 for red, who is to move there.
15. Step 3, expand: the children of this node are added, with priors from the network.
16. Step 4, back up. The network's value is for red, who is to move at the leaf: +0.52 for red is -0.52 for yellow, the player at the root. We back up -0.52: N goes up by one, and Q is the average of the values.
17. Simulation 3, step 1, select. For every child of the root we compute the PUCT score: Q is how good the move has looked so far, zero if unvisited; the second term favours moves with a high prior and few visits, and c_puct sets the balance. We follow the highest score.
18. Step 2, evaluate. The selected node is a leaf, so the network evaluates it: v = -0.43 for red, who is to move there.
19. Step 3, expand: the children of this node are added, with priors from the network.
20. Step 4, back up. The network's value is for red, who is to move at the leaf: -0.43 for red is +0.43 for yellow, the player at the root. We back up +0.43: N goes up by one, and Q is the average of the values.
21. Simulation 4, step 1, select. For every child of the root we compute the PUCT score: Q is how good the move has looked so far, zero if unvisited; the second term favours moves with a high prior and few visits, and c_puct sets the balance. We follow the highest score, and below that we choose with the same rule.
22. Step 2, evaluate. The selected node is a leaf, so the network evaluates it: v = +0.45 for yellow, who is to move there.
23. Step 3, expand: its children are added as well; we don't draw this level.
24. Step 4, back up. Yellow is to move at this leaf, so the value +0.45 is already yellow's. The leaf's visit count goes up by one.
25. The value +0.45 moves up one level: this node's N goes up by one, and Q becomes the average of its values, +0.44.
26. We repeat this for 100 simulations. The tree grows where the search finds promising moves: column 3 collects most of the visits, although the network's prior preferred column 2.
27. The result of the search is the visit distribution at the root: pi. Compared with the network's prior, it moved most of the weight from column 2 to column 3. This is why AlphaZero plays with search, and, as we will see next, why pi is used to train the network.

## SelfPlay

28. Back to the overview. We have seen how MCTS chooses a move. Now the self-play part: how the network's games turn into training data.
29. Self-play starts from the empty board. The same network plays both sides.
30. Move 1. The search runs from the current position, with Dirichlet noise at the root, and gives the visit distribution pi.
31. For the first 10 moves, set by temperature_moves, the move is sampled from pi instead of taking the most visited one. Here column 2 has the most visits, with 0.54, but the sample picked column 5, with 0.26.
32. The position and pi are stored as a training sample. The outcome z is still unknown, because the game is not over yet.
33. The same for every move: search, sample a move from pi, store the sample. Up to move 10, all moves are sampled.
34. From move 11 on, the agent plays the most visited move, like in a real game. pi is still stored as the target in the same way.
35. And so on, until the game is over.
36. Now z is known. Every stored position gets the result from the view of the player to move there: +1 if that player went on to win, -1 if they lost, 0 for a draw. Red won, so all positions where red was to move get +1, the others -1.
37. Why sample the first moves at all? The training target pi is the same either way; temperature_moves only changes which move is played. Without sampling, the agent would play almost the same game every time: only the Dirichlet noise would make games differ, so the training data would cover few positions. Sampling the opening makes every game different. Later moves are played greedily, so the games are still played well. We use 10; AlphaGo Zero sampled the first 30 moves of Go.

## Networks

38. Now the two networks I compare. Both get the same input: the board as two 6 by 7 planes, one with the pieces of the player to move, one with the opponent's pieces. That is 84 numbers, zero or one.
39. The MLP flattens the planes into a vector of 84 numbers and passes it through three fully connected layers of 256 units with ReLU. Two heads: the policy, 7 outputs with a softmax over the legal columns, and the value, through one more hidden layer of 64 units and a tanh, so it lies between -1 and +1. About 172 thousand parameters.
40. The CNN is a small version of the residual network from AlphaGo Zero. A 3 by 3 convolution with 48 channels, then four residual blocks: two 3 by 3 convolutions with batch normalisation, plus a skip connection around them. The policy and value heads first reduce the channels with a 1 by 1 convolution. The parameter count is almost the same as the MLP's, about 171 thousand. The expected advantage: a convolution uses the same 3 by 3 filter at every position, so a pattern like three in a row is learned once and recognised everywhere, while the MLP has to learn it separately at every position. The CNN also has batch normalisation and skip connections, so convolutions are not the only difference.

## Evaluation

41. To measure strength, our agents play against four fixed opponents that never change during training. The weakest: a random legal move.
42. Greedy looks one move ahead: it takes a winning move if there is one, otherwise blocks the opponent's immediate win, otherwise plays randomly.
43. Pure MCTS is the same tree search as before, but without a network: all priors are equal, and a position is evaluated by playing random moves until the game ends. With 100 simulations per move.
44. And the strongest opponent: pure MCTS with 400 simulations per move.
45. The metric is the score: wins count one, draws one half, divided by the number of games. A score of 0.5 means both agents are equally strong under these conditions.
46. Every pairing plays 200 games. In this example: 140 wins, 13 draws and 47 losses give a score of 0.733.
47. With search, our agents are deterministic: two of them would replay the same game over and over. So every game starts with four random moves, and every opening is played twice, once with each colour, so that an unbalanced opening favours neither side. Results are averaged over the three training seeds, and I show the lowest and highest seed as a range.
48. Finally, each network is evaluated in two ways. The raw network plays the move with the highest prior, without any search. In our example position from before, that is column 2.
49. The search agent runs MCTS with 100 simulations, using the same network, and plays the most visited move: column 3. During evaluation there is no Dirichlet noise and no sampling. The raw score measures the network alone; the search score measures what AlphaZero actually plays.

## Results

50. Now the first research question. The CNN and the MLP played each other directly: every CNN seed against every MLP seed, 200 games each. With search, the CNN scores 0.655 against the MLP. The bar shows the mean, the line the lowest and highest seed: all above 0.5.
51. Without search, when both networks play their highest prior, the gap is even larger: 0.708. The search makes up for part of the MLP's weaker network.
52. Against the fixed opponents the picture is the same. With search, both beat random and greedy almost always. Against pure MCTS with 100 simulations, the MLP scores 0.75 and the CNN 0.85; against 400 simulations, the MLP is roughly even, while the CNN reaches 0.70.
53. Without search, the scores drop, the MLP's much more: it is only even with the greedy agent and clearly loses to pure MCTS, while the raw CNN still beats greedy and is close to even against pure MCTS with 400 simulations. The outlines show the scores with search.
54. The price: on our CPU, a CNN run took about 4 hours, an MLP run about 1.2 hours, because every convolution weight is applied at all 42 positions. The CNN reaches the MLP's final level after about 20 to 30 iterations, so it may be the better choice even for the same training time. The timings come from a shared machine, so they are approximate.

## SweepsOverview

55. The second research question: how much do the exploration and search settings matter? We changed one hyperparameter at a time, for both networks, with three seeds each. The main runs use the highlighted values. All agents are evaluated the same way, with 100 simulations and c_puct 1.5, so differences come from training.

## ExplorationIntro

56. Two of the settings we swept control the balance between exploitation and exploration. Exploitation means choosing what looks best right now. Exploration means also trying moves that currently look worse, to find out whether they are better than expected and to see new positions.
57. In our pipeline, two of the settings we swept control this balance. temperature_moves decides how many moves of a self-play game are sampled instead of played greedily, so it controls how varied the games are. c_puct decides how much the search looks at moves with few visits instead of the ones with the best Q. More of either means more exploration.

## Sweeps

58. Temperature, against pure MCTS 100. Less exploration is worse: without sampling, temperature_moves 0, the MLP drops from 0.75 to 0.51, the CNN from 0.85 to 0.74, and 5 is also lower. The effect is larger for the MLP. More sampling, 20, gives results closer to the main runs: slightly lower for the MLP, about the same for the CNN.
59. Against pure MCTS 400 the pattern is the same: temperature 0 is clearly the worst for both networks.
60. c_puct: the small value, 0.5, means less exploration in the tree, and it is worse for both networks, by about 0.1. The larger value, 4, gives results closer to the main runs, slightly lower but within the seed ranges.
61. Against pure MCTS 400: again 0.5 is the weakest setting.

## Exploration

62. What did the sweeps show? Less exploration, temperature_moves 0 or 5 and c_puct 0.5, gave worse results for both networks, and the effect was larger for the MLP. More exploration, 20 and 4, gave results closer to the main runs.
63. A likely reason is the variety of the training data. Without sampled moves, self-play produces many similar or equal games, so the data covers few positions. A small c_puct concentrates the search on the network's preferred moves, so the search can correct the network's mistakes less. And since our evaluation starts from random openings, networks trained on less varied games may meet unfamiliar positions there.
64. The MLP suffers more from reduced exploration, which fits its lack of weight sharing: it cannot transfer what it learned in one position to similar positions, so it depends more on varied data.

## SweepsSimulations

65. The number of simulations during training: the scores change by at most about 0.06, and most seed ranges overlap with those of the main runs.
66. Against pure MCTS 400, the only clear difference is the MLP trained with 25 simulations, which scores lower.

## SimulationsDiscussion

67. This is the surprising result. AlphaZero relies on the search to improve its training targets, so we expected more simulations to give better targets and a stronger network. But the scores changed by at most about 0.06.
68. One explanation is that Connect Four only needs a few simulations. There are at most 7 legal moves, so even 25 simulations can visit each move at the root several times. Additional simulations may change the search distribution only little.
69. The slightly lower scores for 200 simulations lie within the variation between seeds, so they may be noise. If they are real, a possible reason is reduced exploration: with more simulations, a larger share of the visits goes to the best-looking moves, because the exploration term shrinks as the visit counts grow. The other moves are still visited, but pi gets sharper. Sampling moves from this sharper distribution then picks the top move more often and produces less varied games, similar to a lower temperature_moves. We did not measure how varied the games are, so this remains a hypothesis.
70. Fewer simulations gave similar performance at a lower cost. So with a fixed compute budget, fewer simulations may be a good trade-off between compute and performance.

## Conclusion

71. First: in the same pipeline and with the same number of parameters, the CNN clearly outperforms the MLP: 0.655 with search and 0.708 without. The price is about 3.5 times the training time.
72. Second: the exploration settings matter. With less exploration, fewer sampled moves or a smaller c_puct, both networks get worse, the MLP the most.
73. Third: more simulations during training did not help: the scores changed by at most about 0.06. With at most 7 legal moves, a small search may already be enough, so fewer simulations may be a good trade-off for a fixed compute budget.
74. Thank you. I'm happy to take questions.
