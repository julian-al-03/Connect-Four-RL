"""Slides for the talk on training Connect Four agents with the AlphaZero approach.

Each class is one part of the talk; SCENES lists them in order (see README.md).
The tree search example runs the project's own MCTS code (../connect4) with a
made-up network, so every number shown is what the real search computes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from manim import *
from manim.animation.animation import prepare_animation
from manim_slides import Slide

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository root, with connect4/
from connect4.game import ConnectFour  # noqa: E402
from connect4.mcts import MCTS, Node, RolloutEvaluator, visit_counts  # noqa: E402

SCENES = ["Title", "Loop", "SearchTree", "SelfPlay", "Networks", "Evaluation", "Results", "SweepsOverview",
          "ExplorationIntro", "Sweeps", "Exploration", "SweepsSimulations", "SimulationsDiscussion", "Conclusion"]

# ---------------------------------------------------------------------------------------
# Style: black background, white LaTeX text, colour only where it carries meaning
# ---------------------------------------------------------------------------------------
RED_PIECE = RED_C
YELLOW_PIECE = YELLOW_C
BOARD_BLUE = BLUE_E
HIGHLIGHT = YELLOW
POSITIVE = GREEN_C
NEGATIVE = RED_C


def tex(text, size=36, color=WHITE):
    return Tex(text, font_size=size, color=color)


def math(text, size=36, color=WHITE):
    return MathTex(text, font_size=size, color=color)


def signed(x):
    """Format a value with its sign, e.g. +0.52 or -0.43."""
    return f"{x:+.2f}"


class Board(VGroup):
    """A Connect Four board drawn from a game state."""

    PAD = 0.3  # border around the holes, in cells

    def __init__(self, state=None, cell=0.4, **kwargs):
        super().__init__(**kwargs)
        self.frame = RoundedRectangle(width=(7 + self.PAD) * cell, height=(6 + self.PAD) * cell,
                                      corner_radius=0.15 * cell, stroke_width=0, fill_color=BOARD_BLUE,
                                      fill_opacity=1)
        self.holes = VGroup(*[self.disc(BLACK).move_to(self.pos(r, c)) for r in range(6) for c in range(7)])
        self.pieces = VGroup()
        self.add(self.frame, self.holes, self.pieces)
        if state is not None:
            for r in range(6):
                for c in range(7):
                    if state.board[r, c]:
                        self.pieces.add(self.disc(RED_PIECE if state.board[r, c] == 1 else YELLOW_PIECE)
                                        .move_to(self.pos(r, c)))

    @property
    def cell(self):
        return self.frame.width / (7 + self.PAD)

    def pos(self, row, col):
        """Centre of a cell; row 0 is the top row."""
        return self.frame.get_center() + RIGHT * (col - 3) * self.cell + UP * (2.5 - row) * self.cell

    def disc(self, color):
        return Circle(radius=0.38 * self.cell, stroke_width=0, fill_color=color, fill_opacity=1)


# ---------------------------------------------------------------------------------------
# The example search
# ---------------------------------------------------------------------------------------
# A legal position in which only columns 2, 3 and 4 are still open; yellow is to move.
EXAMPLE_MOVES = [3, 6, 6, 1, 0, 3, 5, 4, 0, 3, 1, 1, 2, 6, 6, 0, 5, 6, 1, 1, 0, 0, 6, 0, 1, 5, 5, 5, 5]
C_PUCT = 1.5
TOTAL_SIMULATIONS = 100
DETAILED_SIMULATIONS = 4


def example_position():
    state = ConnectFour()
    for move in EXAMPLE_MOVES:
        state = state.play(move)
    return state


class ToyNetwork:
    """A made-up policy-value network, so the example does not depend on a trained model.

    At the root it prefers column 2. Deeper in the tree it judges positions by who owns the
    first new cell of columns 2 and 3: column 2 turns out to be bad for the player at the root,
    column 3 good. Everything else is deterministic noise.
    """

    ROOT_PRIORS = {2: 0.50, 3: 0.35, 4: 0.15}

    def __init__(self, root):
        self.root = root
        self.root_heights = root.heights.copy()

    def _owner(self, state, col):
        if state.heights[col] <= self.root_heights[col]:
            return 0
        return int(state.board[5 - self.root_heights[col], col])

    def __call__(self, state):
        legal = np.flatnonzero(state.legal_moves())
        seed = int(hashlib.md5(state.board.tobytes()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        priors = np.zeros(7)
        if (state.board == self.root.board).all():
            for col, p in self.ROOT_PRIORS.items():
                priors[col] = p
        else:
            priors[legal] = rng.dirichlet([3.0] * len(legal))
        value = rng.uniform(-0.15, 0.15)  # from the view of the player to move at the root
        if self._owner(state, 2) == self.root.player:
            value -= 0.5
        if self._owner(state, 3) == self.root.player:
            value += 0.4
        value = float(np.clip(value, -0.95, 0.95))
        return priors, value if state.player == self.root.player else -value


def snapshot(root):
    """{path of columns: (visits, Q, prior)} for every node in the tree."""
    stats, stack = {}, [((), root)]
    while stack:
        path, node = stack.pop()
        stats[path] = (node.visits, node.q(), node.prior)
        stack.extend((path + (col,), child) for col, child in node.children.items())
    return stats


def run_example_search():
    """Run the project's MCTS on the example position and record every simulation."""
    root_state = example_position()
    network = ToyNetwork(root_state)
    calls = []

    def evaluate(state):
        priors, value = network(state)
        calls.append((priors, value))
        return priors, value

    mcts = MCTS(evaluate, num_simulations=1, c_puct=C_PUCT)
    root = Node(root_state, prior=1.0)
    simulations = []
    before = snapshot(root)
    for _ in range(TOTAL_SIMULATIONS):
        calls.clear()
        mcts._simulate(root)
        after = snapshot(root)
        path = sorted((p for p in after if after[p][0] > before.get(p, (0,))[0]), key=len)
        priors, value = calls[0] if calls else (None, None)
        simulations.append({"before": before, "after": after, "leaf": path[-1], "priors": priors,
                            "value": value, "expanded": bool(calls)})
        before = after
    return root_state, simulations


# ---------------------------------------------------------------------------------------
# The example self-play game
# ---------------------------------------------------------------------------------------
TEMPERATURE_MOVES = 10
SELFPLAY_SIMULATIONS = 100
SELFPLAY_SEED = 10  # a short game in which the first move is sampled, not the most visited one


def run_example_game():
    """One self-play game, following connect4.selfplay.self_play_game but keeping the moves.

    The search evaluates leaves with random playouts (pure MCTS), standing in for a network.
    """
    rng = np.random.default_rng(SELFPLAY_SEED)
    mcts = MCTS(RolloutEvaluator(SELFPLAY_SEED), num_simulations=SELFPLAY_SIMULATIONS, c_puct=C_PUCT,
                seed=SELFPLAY_SEED)
    state, moves = ConnectFour(), []
    while not state.is_terminal():
        pi = visit_counts(mcts.search(state, add_noise=True))
        pi /= pi.sum()
        sampled = state.num_moves < TEMPERATURE_MOVES
        move = int(rng.choice(len(pi), p=pi)) if sampled else int(np.argmax(pi))
        moves.append({"state": state, "pi": pi, "move": move, "sampled": sampled, "player": state.player})
        state = state.play(move)
    first_player_result = state.terminal_value() * state.player
    for m in moves:
        m["z"] = first_player_result * m["player"]
    return moves, state


def winning_line(state):
    """The four cells of a finished game's winning line, or None after a draw."""
    for r in range(6):
        for c in range(7):
            player = state.board[r, c]
            if not player:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + k * dr, c + k * dc) for k in range(4)]
                if all(0 <= rr < 6 and 0 <= cc < 7 and state.board[rr, cc] == player for rr, cc in cells):
                    return cells
    return None


# ---------------------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------------------
SLIDE_COUNTS = Path(__file__).parent / "slide_counts.json"  # slides per scene, written while rendering


class FastSlide(Slide):
    """A slide that starts moving at once after a click and shows its number in the corner.

    Manim's default rate function eases in, so the first moments of an animation look like
    a pause after pressing the key. The first animation of each slide eases out instead.

    Slide numbers run through the whole talk. Each scene starts after the slides of the scenes
    before it, as recorded in slide_counts.json by the last render, so ./render.sh (which renders
    all scenes in order) keeps them right after a scene gains or loses slides.
    """

    SHOW_NUMBER = True

    def __init__(self, *args, **kwargs):
        # render.sh sets SLIDES_FOLDER so that each quality gets its own folder
        kwargs.setdefault("output_folder", Path(os.environ.get("SLIDES_FOLDER", "slides")))
        super().__init__(*args, **kwargs)

    def setup(self):
        super().setup()
        name = type(self).__name__
        counts = json.loads(SLIDE_COUNTS.read_text()) if SLIDE_COUNTS.exists() else {}
        self._number = sum(counts.get(s, 0) for s in SCENES[:SCENES.index(name)]) if name in SCENES else 0
        self._slides_here = 0
        self._number_label = None

    def next_slide(self, *args, **kwargs):
        super().next_slide(*args, **kwargs)
        self._starting = True
        self._number += 1
        self._slides_here += 1
        if self.SHOW_NUMBER:
            if self._number_label is not None:
                self.remove(self._number_label)
            self._number_label = tex(str(self._number), 24, GREY_B).to_corner(DR, buff=0.3).set_z_index(10)
            self.add(self._number_label)

    def tear_down(self):
        super().tear_down()
        counts = json.loads(SLIDE_COUNTS.read_text()) if SLIDE_COUNTS.exists() else {}
        counts[type(self).__name__] = self._slides_here
        SLIDE_COUNTS.write_text(json.dumps(counts, indent=2) + "\n")

    def play(self, *animations, **kwargs):
        if getattr(self, "_starting", False) and "rate_func" not in kwargs:
            animations = [prepare_animation(a) for a in animations]
            for animation in animations:
                if animation.rate_func is rate_functions.smooth:  # leave e.g. Indicate's there-and-back alone
                    animation.rate_func = rate_functions.ease_out_cubic
        self._starting = False
        super().play(*animations, **kwargs)


class Title(FastSlide):
    SHOW_NUMBER = False

    def construct(self):
        self.next_slide(notes=(
            "My project: training agents for Connect Four with the AlphaZero approach. "
            "The agent knows only the rules of the game. Everything else it learns from games against itself. "
            "I compare two network architectures in this setup, an MLP and a CNN, but first I'll explain the approach."))
        title = tex(r"Connect Four with the AlphaZero approach", 54)
        state = ConnectFour()
        for move in [3, 3, 2, 4, 4, 2, 5]:
            state = state.play(move)
        board = Board(state, cell=0.5)
        author = tex(r"Julian Albers \quad Deep Neural Networks (ELE680) \quad 11.11.2026", 30, GREY_B)
        VGroup(title, board, author).arrange(DOWN, buff=0.6)
        self.play(Write(title))
        self.play(FadeIn(board))
        self.play(FadeIn(author))


def loop_diagram():
    """The parts of the AlphaZero loop diagram, in their final positions."""
    def box(text, width):
        frame = RoundedRectangle(width=width, height=1.1, corner_radius=0.15, color=WHITE, stroke_width=2)
        return VGroup(frame, tex(text, 34).move_to(frame))

    d = {}
    d["heading"] = tex(r"The AlphaZero training loop", 44).to_edge(UP, buff=0.5)
    d["network"] = box("network", 2.6).move_to(UP * 1.2)
    d["selfplay"] = box("self-play games", 3.6).move_to(RIGHT * 3.6 + DOWN * 1.7)
    d["to_play"] = CurvedArrow(d["network"].get_right(), d["selfplay"].get_top(), angle=-PI / 3, color=GREY_B)
    d["network_note"] = tex(r"position $\mapsto$ the move to play", 24, GREY_A).next_to(d["network"], DOWN, buff=0.15)
    d["play_text"] = Tex(r"every move \\ chosen by ", r"MCTS", font_size=28, color=GREY_A).move_to(RIGHT * 4.75 + UP * 0.6)
    d["data"] = box("training data", 3.2).move_to(LEFT * 3.6 + DOWN * 1.7)
    d["to_data"] = Arrow(d["selfplay"].get_left(), d["data"].get_right(), buff=0.15, color=GREY_B)
    d["sample"] = math(r"(s,\ \boldsymbol{\pi},\ z)", 36).next_to(d["to_data"], UP, buff=0.15)
    d["to_net"] = CurvedArrow(d["data"].get_top(), d["network"].get_left(), angle=-PI / 3, color=GREY_B)
    d["train_text"] = tex(r"train", 28, GREY_A).next_to(d["to_net"], LEFT, buff=0.1).shift(UP * 0.4)
    d["repeat"] = tex(r"repeat", 30, GREY_B).move_to(DOWN * 0.3)
    return d


class Loop(FastSlide):
    def construct(self):
        d = loop_diagram()
        self.next_slide(notes=(
            "AlphaZero is a loop with two parts. At its centre is a network that looks at a position and "
            "suggests moves and how good the position is. Roughly, it is a function from the current position "
            "to the move we should make. I'll treat it as a black box for now."))
        self.play(FadeIn(d["heading"]), FadeIn(d["network"]))
        self.play(FadeIn(d["network_note"]))

        self.next_slide(notes=(
            "First, the network plays games against itself. It does not play its raw suggestions: "
            "every move is chosen by a tree search, MCTS, which uses the network to look ahead."))
        self.play(Create(d["to_play"]), FadeIn(d["selfplay"]), FadeIn(d["play_text"]))

        self.next_slide(notes=(
            "Every position of these games becomes a training sample: the position s, the result of the search pi, "
            "and the final outcome of the game z."))
        self.play(GrowArrow(d["to_data"]), FadeIn(d["data"]), FadeIn(d["sample"]))

        self.next_slide(notes=(
            "Then the network is trained on this data, and the improved network plays the next games. "
            "In theory, better network, better search, better data, better network, and so on."))
        self.play(Create(d["to_net"]), FadeIn(d["train_text"]))
        self.play(FadeIn(d["repeat"]))

        self.next_slide(notes="The key ingredient is the search, so let's look at how MCTS works.")
        mcts = d["play_text"][1]
        self.play(mcts.animate.set_color(HIGHLIGHT), Create(SurroundingRectangle(mcts, color=HIGHLIGHT, buff=0.08)))


class SearchTree(FastSlide):
    def construct(self):
        root_state, sims = run_example_search()
        first = sims[0]

        # -- The network as a black box ------------------------------------------------
        self.next_slide(notes=(
            "The building block of AlphaZero is a network that looks at a position and returns two things: "
            "a policy p, a probability for each of the 7 columns, and a value v, how good the position is "
            "for the player to move, between -1 and +1. For now the network is a black box. "
            "In this example position only three columns are still open, which keeps the pictures small."))
        board = Board(root_state, cell=0.42).move_to(LEFT * 4.2 + UP * 0.6)
        to_move = tex(r"yellow to move", 28, GREY_A).next_to(board, DOWN, buff=0.25)
        network = VGroup(Rectangle(width=2.4, height=1.3, color=WHITE, stroke_width=2), tex("network", 36))
        network.move_to(UP * 0.6)
        arrow_in = Arrow(board.get_right(), network.get_left(), buff=0.25, color=GREY_B)
        bars = VGroup()
        for col in range(7):
            p = first["priors"][col]
            bar = Rectangle(width=0.32, height=max(2.2 * p, 0.02), stroke_width=0, fill_color=BLUE_C,
                            fill_opacity=1)
            bars.add(bar)
        bars.arrange(RIGHT, buff=0.12, aligned_edge=DOWN).move_to(RIGHT * 4.3 + UP * 1.2)
        bar_values = VGroup(*[math(f"{first['priors'][c]:.2f}", 22).next_to(bars[c], UP, buff=0.08)
                              for c in range(7) if first["priors"][c] > 0])
        columns = VGroup(*[math(str(c), 22, GREY_B).next_to(bars[c], DOWN, buff=0.12) for c in range(7)])
        p_label = math(r"\mathbf{p}", 40, BLUE_C).next_to(bars, LEFT, buff=0.4)
        v_label = math(rf"v = {signed(first['value'])}", 40).next_to(bars, DOWN, buff=0.9)
        arrow_out = Arrow(network.get_right(), p_label.get_left(), buff=0.2, color=GREY_B)
        arrow_v = Arrow(network.get_right(), v_label.get_left(), buff=0.2, color=GREY_B)
        self.play(FadeIn(board), FadeIn(to_move))
        self.play(GrowArrow(arrow_in), Create(network[0]), Write(network[1]))
        self.play(GrowArrow(arrow_out), FadeIn(p_label), GrowFromEdge(bars, DOWN), FadeIn(columns))
        self.play(FadeIn(bar_values))
        self.play(GrowArrow(arrow_v), Write(v_label))

        self.next_slide(notes=(
            "Important for what follows: p and v are always from the view of the player to move, here yellow. "
            "The game is zero-sum, so a value of +0.8 for yellow means -0.8 for red."))
        view = VGroup(
            tex(r"$\mathbf{p}$ and $v$ are always for the player to move", 32),
            math(r"v = +0.8 \text{ for yellow} \quad\Longleftrightarrow\quad v = -0.8 \text{ for red}", 32, GREY_A),
        ).arrange(DOWN, buff=0.3).move_to(DOWN * 2.6)
        self.play(FadeIn(view[0]))
        self.play(FadeIn(view[1]))

        # -- Layout of the tree ---------------------------------------------------------
        root_xy = np.array([-2.6, 2.3, 0])
        child_x = {2: -5.4, 3: -2.6, 4: 0.2}
        child_y, grand_y = 0.0, -2.5

        def node_xy(path):
            if len(path) == 0:
                return root_xy
            if len(path) == 1:
                return np.array([child_x[path[0]], child_y, 0])
            siblings = sorted(c for c in range(7) if root_state.play(path[0]).legal_moves()[c])
            offset = (siblings.index(path[1]) - (len(siblings) - 1) / 2) * 0.9
            return np.array([child_x[path[0]] + offset, grand_y, 0])

        # Right-hand side: the simulation counter, the four steps and the network
        counter = tex(r"Simulation 1", 34).move_to(RIGHT * 4.3 + UP * 3.2)
        step_names = ["1. Select", "2. Evaluate", "3. Expand", "4. Back up"]
        steps = VGroup(*[tex(s, 32, GREY_B) for s in step_names]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        steps.next_to(counter, DOWN, buff=0.4).set_x(4.3)
        net_small = VGroup(Rectangle(width=1.9, height=0.8, color=WHITE, stroke_width=2), tex("network", 28))
        net_small.move_to(RIGHT * 4.3 + DOWN * 1.7)
        net_out = VGroup()

        def show_steps(active):
            return [s.animate.set_color(HIGHLIGHT if i == active else GREY_B) for i, s in enumerate(steps)]

        self.next_slide(notes=(
            "Instead of trusting the network directly, AlphaZero runs a Monte Carlo tree search. "
            "The tree starts with a single node: the current position."))
        root_board = Board(root_state, cell=0.2).move_to(root_xy)
        heading = tex(r"Monte Carlo tree search", 40).to_corner(UL, buff=0.5)
        self.play(FadeOut(VGroup(arrow_in, arrow_out, arrow_v, bars, bar_values, columns, p_label, v_label, to_move,
                                 view)),
                  ReplacementTransform(board, root_board), ReplacementTransform(network, net_small))
        # Who is to move on each level of the tree: yellow at the root, then they alternate
        turn_y = {0: root_xy[1], 1: child_y, 2: grand_y}
        turns = VGroup(*[Circle(radius=0.15, stroke_width=0, fill_opacity=1,
                                fill_color=YELLOW_PIECE if depth % 2 == 0 else RED_PIECE).move_to([-6.85, y, 0])
                         for depth, y in turn_y.items()])
        turns_label = tex(r"to move", 22, GREY_B).next_to(turns[0], UP, buff=0.15).to_edge(LEFT, buff=0.15)
        self.play(FadeIn(heading), FadeIn(counter), FadeIn(steps))

        nodes, labels, edges = {(): root_board}, {}, {}
        self.play(FadeIn(turns[0]), FadeIn(turns_label))

        def child_node(path):
            if len(path) == 1:
                b = Board(root_state.play(path[0]), cell=0.14).move_to(node_xy(path))
                row = 5 - root_state.heights[path[0]]
                ring = Circle(radius=0.5 * b.cell, color=WHITE, stroke_width=2).move_to(b.pos(row, path[0]))
                return VGroup(b.set_opacity(0.35), ring)  # the ring marks the move just played
            return Circle(radius=0.14, color=GREY_B, stroke_width=2).move_to(node_xy(path))

        def edge(path):
            parent, child = nodes[path[:-1]], nodes[path]
            return Line(parent.get_bottom(), child.get_top(), color=GREY_C, stroke_width=2, buff=0.08).set_z_index(-1)

        def stat_label(path, stats):
            visits, q, prior = stats[path]
            if len(path) == 2:  # little room on the second level: only the visit count
                return math(rf"{visits}", 20).next_to(nodes[path], DOWN, buff=0.1)
            lines = [math(rf"P = {prior:.2f}", 26, BLUE_C), math(rf"N = {visits}", 26),
                     math(rf"Q = {signed(q) if visits else '0'}", 26)]
            group = VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            return group.next_to(nodes[path], RIGHT, buff=0.15)

        def expand(path, stats):
            """Draw the children of `path` (unvisited) with their priors."""
            new_paths = sorted(p for p in stats if len(p) == len(path) + 1 and p[:len(path)] == path)
            anims = []
            for p in new_paths:
                nodes[p] = child_node(p)
                edges[p] = edge(p)
                anims += [FadeIn(nodes[p]), Create(edges[p])]
                if len(p) == 1:
                    labels[p] = stat_label(p, stats)
                    anims.append(FadeIn(labels[p]))
            return anims

        def update_stats(path, stats):
            """Make a node solid and show its N and Q."""
            anims = []
            if len(path) >= 1:
                anims.append(nodes[path][0].animate.set_opacity(1) if len(path) == 1
                             else nodes[path].animate.set_stroke(WHITE).set_fill(WHITE, opacity=1))
                new = stat_label(path, stats)
                if path in labels:
                    anims.append(Transform(labels[path], new))
                else:
                    labels[path] = new
                    anims.append(FadeIn(new))
            return anims

        def beside(mob, path):
            """Put a number next to a node: above its top-right corner, or below a small node."""
            if len(path) == 2:
                return mob.next_to(nodes[path], DOWN, buff=0.45)
            return mob.next_to(nodes[path], UP, buff=0.08, aligned_edge=RIGHT).shift(RIGHT * 0.9)

        def mover(depth):
            """The player to move at a node `depth` moves below the root (yellow moves at the root)."""
            return "yellow" if depth % 2 == 0 else "red"

        def network_output(sim):
            if not sim["expanded"]:
                return VGroup(tex(r"game over", 26)).next_to(net_small, DOWN, buff=0.25)
            ps = ", ".join(f"{sim['priors'][c]:.2f}" for c in range(7) if sim["priors"][c] > 0)
            player = mover(len(sim["leaf"]))
            return VGroup(math(rf"\mathbf{{p}} = ({ps})", 26, BLUE_C),
                          tex(rf"$v = {signed(sim['value'])}$ for {player}", 26))\
                .arrange(DOWN, buff=0.12).next_to(net_small, DOWN, buff=0.25)


        cleanup = []  # leftovers of the previous step, removed with the next click's first animation
        for k in range(DETAILED_SIMULATIONS):
            sim = sims[k]
            leaf = sim["leaf"]
            new_counter = Transform(counter, tex(rf"Simulation {k + 1}", 34).move_to(counter))

            # 1. Select (the first simulation starts at an unexpanded root: nothing to select)
            if leaf:
                self.next_slide(notes=(
                    f"Simulation {k + 1}, step 1, select. For every child of the root we compute the PUCT score: "
                    "Q is how good the move has looked so far, zero if unvisited; the second term favours moves "
                    "with a high prior and few visits, and c_puct sets the balance. We follow the highest score"
                    + (", and below that we choose with the same rule." if len(leaf) > 1 else ".")))
                n_root = sim["before"][()][0]
                scores = {}
                for col in child_x:
                    visits, q, prior = sim["before"][(col,)]
                    scores[col] = q + C_PUCT * prior * np.sqrt(n_root) / (1 + visits)
                formula = math(r"Q + c_{\mathrm{puct}}\, P\, \frac{\sqrt{N_{\mathrm{parent}}}}{1 + N}", 32)
                formula.next_to(steps, DOWN, buff=0.45).set_x(4.3)
                score_labels = VGroup(*[
                    beside(math(f"{scores[c]:.2f}", 28, HIGHLIGHT if c == leaf[0] else GREY_A), (c,))
                    for c in child_x])
                self.play(new_counter, *show_steps(0), FadeIn(formula), FadeIn(score_labels), *cleanup)
                for i in range(len(leaf)):
                    self.play(edges[leaf[:i + 1]].animate.set_color(HIGHLIGHT).set_stroke(width=4), run_time=0.5)
                cleanup = [FadeOut(score_labels), FadeOut(formula)]
            else:
                cleanup.append(new_counter)

            # 2. Evaluate
            if leaf:
                note = (f"Step 2, evaluate. The selected node is a leaf, so the network evaluates it: "
                        f"v = {signed(sim['value'])} for {mover(len(leaf))}, who is to move there.")
            else:
                note = (f"Simulation 1, step 2, evaluate. The root has no children yet, so it is the leaf. "
                        f"The network gives the priors for the three moves and v = {signed(sim['value'])} for yellow.")
            self.next_slide(notes=note)
            new_out = network_output(sim)
            self.play(*show_steps(1), Indicate(nodes[leaf], color=HIGHLIGHT, scale_factor=1.15),
                      FadeOut(net_out), FadeIn(new_out), *cleanup)
            net_out, cleanup = new_out, []

            # 3. Expand
            if sim["expanded"]:
                if not leaf:
                    note = ("Step 3, expand: one child per legal move. Each starts with N = 0 visits, "
                            "Q = 0 and its prior P from the network.")
                elif len(leaf) == 1:
                    note = "Step 3, expand: the children of this node are added, with priors from the network."
                else:
                    note = "Step 3, expand: its children are added as well; we don't draw this level."
                self.next_slide(notes=note)
                anims = expand(leaf, sim["after"]) if len(leaf) < 2 else []
                if len(leaf) < 2 and turns[len(leaf) + 1] not in self.mobjects:  # a new level of the tree
                    anims.append(FadeIn(turns[len(leaf) + 1]))
                self.play(*show_steps(2), *anims)

            # 4. Back up: the value, from the view of yellow at the root, climbs the path one level per click
            if not leaf:
                self.next_slide(notes="Step 4, back up: the root only counts the visit, N = 1.")
                self.play(*show_steps(3))
                continue
            value = sim["value"] if len(leaf) % 2 == 0 else -sim["value"]  # yellow's view
            if len(leaf) % 2:
                note = (f"Step 4, back up. The network's value is for {mover(len(leaf))}, who is to move at the leaf: "
                        f"{signed(sim['value'])} for red is {signed(value)} for yellow, the player at the root. "
                        f"We back up {signed(value)}: N goes up by one, and Q is the average of the values.")
            else:
                note = (f"Step 4, back up. Yellow is to move at this leaf, so the value {signed(value)} is already "
                        f"yellow's. The leaf's visit count goes up by one.")
            self.next_slide(notes=note)
            tag = beside(math(signed(value), 28, HIGHLIGHT), leaf)
            self.play(*show_steps(3), FadeIn(tag), *update_stats(leaf, sim["after"]))
            for depth in range(len(leaf) - 1, 0, -1):
                path = leaf[:depth]
                q = sim["after"][path][1]
                self.next_slide(notes=(
                    f"The value {signed(value)} moves up one level: this node's N goes up by one, "
                    f"and Q becomes the average of its values, {signed(q)}."))
                moved = beside(math(signed(value), 28, HIGHLIGHT), path)
                self.play(ReplacementTransform(tag, moved), *update_stats(path, sim["after"]))
                tag = moved
            cleanup = [FadeOut(tag), *[e.animate.set_color(GREY_C).set_stroke(width=2) for e in edges.values()]]

        # -- Fast forward ---------------------------------------------------------------
        self.next_slide(notes=(
            "We repeat this for 100 simulations. The tree grows where the search finds promising moves: "
            "column 3 collects most of the visits, although the network's prior preferred column 2."))
        final = sims[-1]["after"]
        self.play(*[s.animate.set_color(GREY_B) for s in steps], FadeOut(net_out), *cleanup)
        anims = [Transform(counter, tex(rf"Simulation {TOTAL_SIMULATIONS}", 34).move_to(counter))]
        for col in child_x:
            for p in sorted(p for p in final if len(p) == 2 and p[0] == col):
                if p not in nodes:
                    nodes[p] = child_node(p)
                    edges[p] = edge(p)
                    anims += [FadeIn(nodes[p]), Create(edges[p])]
        self.play(*anims)
        anims = []
        for path in [p for p in final if 1 <= len(p) <= 2]:
            if final[path][0]:
                anims += update_stats(path, final)
        self.play(*anims)
        dots = VGroup(*[math(r"\vdots", 30, GREY_B).move_to([child_x[c], grand_y - 1.0, 0]) for c in child_x])
        self.play(FadeIn(dots))

        # -- Search distribution ---------------------------------------------------------
        self.next_slide(notes=(
            "The result of the search is the visit distribution at the root: pi. Compared with the network's "
            "prior, it moved most of the weight from column 2 to column 3. This is why AlphaZero plays with search, "
            "and, as we will see next, why pi is used to train the network."))
        visits = {c: final[(c,)][0] for c in child_x}
        total = sum(visits.values())
        pi_formula = math(r"\pi_a = \frac{N_a}{\sum_b N_b}", 38).next_to(counter, DOWN, buff=0.5).set_x(4.3)
        prior_row = math(r"\mathbf{p} = (" + ", ".join(f"{ToyNetwork.ROOT_PRIORS[c]:.2f}" for c in child_x) + ")",
                         32, BLUE_C)
        pi_row = math(r"\boldsymbol{\pi} = (" + ", ".join(f"{visits[c] / total:.2f}" for c in child_x) + ")",
                      32, HIGHLIGHT)
        rows = VGroup(prior_row, pi_row).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        rows.next_to(pi_formula, DOWN, buff=0.5).set_x(4.3)
        caption = tex(r"columns 2, 3, 4", 26, GREY_B).next_to(rows, DOWN, buff=0.25)
        self.play(FadeOut(steps), FadeIn(pi_formula))
        self.play(FadeIn(prior_row), FadeIn(caption))
        self.play(TransformFromCopy(VGroup(*[labels[(c,)][1] for c in child_x]), pi_row))
        best = max(visits, key=visits.get)
        self.play(Create(SurroundingRectangle(VGroup(nodes[(best,)], labels[(best,)]), color=HIGHLIGHT, buff=0.12)))


class SelfPlay(FastSlide):
    def construct(self):
        moves, final_state = run_example_game()

        # -- Back to the overview --------------------------------------------------------
        d = loop_diagram()
        d["play_text"][1].set_color(HIGHLIGHT)
        self.next_slide(notes=(
            "Back to the overview. We have seen how MCTS chooses a move. Now the self-play part: "
            "how the network's games turn into training data."))
        self.play(FadeIn(VGroup(*d.values())))
        self.play(d["selfplay"][0].animate.set_stroke(HIGHLIGHT, width=4),
                  d["data"][0].animate.set_stroke(HIGHLIGHT, width=4),
                  d["to_data"].animate.set_color(HIGHLIGHT))

        # -- Layout ----------------------------------------------------------------------
        self.next_slide(notes=(
            "Self-play starts from the empty board. The same network plays both sides."))
        heading = tex(r"Self-play", 40).to_corner(UL, buff=0.5)
        board = Board(ConnectFour(), cell=0.5).move_to(LEFT * 3.4 + DOWN * 1.2)
        heights = [0] * 7
        counter = tex(r"Move 1", 34).move_to(RIGHT * 3.7 + UP * 3.1)
        rule = VGroup(tex(r"\texttt{temperature\_moves} $= 10$", 28, GREY_A))
        rule.next_to(counter, DOWN, buff=0.3)
        data_title = tex(r"training data", 30, GREY_A).move_to(RIGHT * 3.7 + UP * 1.0)
        self.play(FadeOut(VGroup(*d.values())), FadeIn(heading), FadeIn(board), FadeIn(counter),
                  FadeIn(rule), FadeIn(data_title))

        def pi_bars(pi):
            group = VGroup()
            for col in range(7):
                bar = Rectangle(width=0.3, height=max(1.5 * pi[col], 0.02), stroke_width=0, fill_color=HIGHLIGHT,
                                fill_opacity=1)
                bar.move_to(board.pos(0, col) + UP * (0.45 + 0.02), aligned_edge=DOWN)
                group.add(bar)
            values = VGroup(*[math(f"{pi[c]:.2f}", 20, GREY_A).next_to(group[c], UP, buff=0.06)
                              for c in range(7) if pi[c] >= 0.05])
            return VGroup(group, values)

        def drop(move, player):
            col = move
            row = 5 - heights[col]
            heights[col] += 1
            piece = board.disc(RED_PIECE if player == 1 else YELLOW_PIECE)
            piece.move_to(board.pos(0, col) + UP * 1.2 * board.cell)
            board.pieces.add(piece)
            return piece.animate.move_to(board.pos(row, col))

        def sample_row(index, m):
            number = math(rf"{index + 1}", 24, GREY_B)
            mini = Board(m["state"], cell=0.1)
            bars = VGroup(*[Rectangle(width=0.07, height=max(0.55 * p, 0.01), stroke_width=0,
                                      fill_color=HIGHLIGHT, fill_opacity=1) for p in m["pi"]])
            bars.arrange(RIGHT, buff=0.025, aligned_edge=DOWN)
            z = math(r"z = \,?", 26, GREY_B)
            row = VGroup(number, mini, bars, z).arrange(RIGHT, buff=0.3)
            bars.align_to(mini, DOWN)
            return row

        def place_row(row, slot):
            """Line the rows up by their boards."""
            return row.shift(np.array([3.5, 0.3 - 0.75 * slot, 0]) - row[1].get_center())

        def row_position(slot):
            return np.array([3.5, 0.3 - 0.75 * slot, 0])

        rows = {}
        rule_texts = {
            True: tex(r"first 10 moves: sample $a \sim \boldsymbol{\pi}$", 28),
            False: tex(r"afterwards: most visited move", 28),
        }
        for r in rule_texts.values():
            r.next_to(rule, DOWN, buff=0.2)
        current_rule = None

        def play_move(index, bars_now=None):
            """Animate move `index`; returns the new π bars."""
            nonlocal current_rule
            m = moves[index]
            anims = [Transform(counter, tex(rf"Move {index + 1}", 34).move_to(counter))]
            new_bars = pi_bars(m["pi"])
            anims.append(Transform(bars_now, new_bars) if bars_now is not None else FadeIn(new_bars))
            bars_now = bars_now if bars_now is not None else new_bars
            if current_rule is None or current_rule is not m["sampled"]:
                target = rule_texts[m["sampled"]]
                anims.append(FadeIn(target) if current_rule is None else ReplacementTransform(rule_texts[current_rule], target))
                current_rule = m["sampled"]
            return bars_now, anims

        # -- Move 1, step by step --------------------------------------------------------
        m = moves[0]
        self.next_slide(notes=(
            "Move 1. The search runs from the current position, with Dirichlet noise at the root, "
            "and gives the visit distribution pi."))
        bars_now, anims = play_move(0)
        self.play(*anims)

        best = int(np.argmax(m["pi"]))
        self.next_slide(notes=(
            f"For the first 10 moves, set by temperature_moves, the move is sampled from pi instead of taking the "
            f"most visited one. Here column {best} has the most visits, with {m['pi'][best]:.2f}, but the sample "
            f"picked column {m['move']}, with {m['pi'][m['move']]:.2f}."))
        choice = SurroundingRectangle(bars_now[0][m["move"]], color=WHITE, buff=0.06)
        self.play(Create(choice))
        self.play(drop(m["move"], m["player"]))

        self.next_slide(notes=(
            "The position and pi are stored as a training sample. The outcome z is still unknown, "
            "because the game is not over yet."))
        rows[0] = place_row(sample_row(0, m), 0)
        self.play(FadeOut(choice), FadeIn(rows[0], shift=RIGHT * 0.3))

        # -- Moves 2 to 10: sampled ------------------------------------------------------
        self.next_slide(notes=(
            f"The same for every move: search, sample a move from pi, store the sample. Up to move "
            f"{TEMPERATURE_MOVES}, all moves are sampled."))
        for index in range(1, TEMPERATURE_MOVES):
            m = moves[index]
            bars_now, anims = play_move(index, bars_now=bars_now)
            choice = SurroundingRectangle(pi_bars(m["pi"])[0][m["move"]], color=WHITE, buff=0.06)
            row_anims = []
            if index < 3:
                rows[index] = place_row(sample_row(index, m), index)
                row_anims.append(FadeIn(rows[index], shift=RIGHT * 0.3))
            elif index == 3:
                rows["dots"] = math(r"\vdots", 30, GREY_B).move_to(row_position(3))
                row_anims.append(FadeIn(rows["dots"]))
            self.play(*anims, run_time=0.5)
            self.play(Create(choice), run_time=0.3)
            self.play(drop(m["move"], m["player"]), FadeOut(choice), *row_anims, run_time=0.5)

        # -- Move 11: the most visited move ----------------------------------------------
        index = TEMPERATURE_MOVES
        m = moves[index]
        self.next_slide(notes=(
            f"From move {TEMPERATURE_MOVES + 1} on, the agent plays the most visited move, like in a real game. "
            "pi is still stored as the target in the same way."))
        bars_now, anims = play_move(index, bars_now=bars_now)
        self.play(*anims)
        choice = SurroundingRectangle(pi_bars(m["pi"])[0][m["move"]], color=WHITE, buff=0.06)
        self.play(Create(choice))
        self.play(drop(m["move"], m["player"]), FadeOut(choice))

        # -- Until the end of the game ---------------------------------------------------
        self.next_slide(notes="And so on, until the game is over.")
        for index in range(TEMPERATURE_MOVES + 1, len(moves)):
            m = moves[index]
            bars_now, anims = play_move(index, bars_now=bars_now)
            self.play(*anims, run_time=0.4)
            self.play(drop(m["move"], m["player"]), run_time=0.4)
        last = len(moves) - 1
        rows[last] = place_row(sample_row(last, moves[last]), 4)
        line = winning_line(final_state)
        winner = "red" if moves[0]["z"] * moves[0]["player"] > 0 else "yellow"
        win = VGroup(*[Circle(radius=0.42 * board.cell, color=WHITE, stroke_width=4).move_to(board.pos(r, c))
                       for r, c in (line or [])])
        anims = [FadeOut(bars_now), FadeIn(rows[last], shift=RIGHT * 0.3), Create(win)]
        result = tex(rf"{winner} wins" if line else "draw", 34).next_to(board, UP, buff=0.3)
        self.play(*anims, FadeIn(result))

        # -- The outcome z ------------------------------------------------------------------
        self.next_slide(notes=(
            f"Now z is known. Every stored position gets the result from the view of the player to move there: "
            f"+1 if that player went on to win, -1 if they lost, 0 for a draw. {winner.capitalize()} won, so all "
            f"positions where {winner} was to move get +1, the others -1."))
        z_anims = []
        for key, row in rows.items():
            if key == "dots":
                continue
            z = moves[key]["z"]
            color = POSITIVE if z > 0 else NEGATIVE if z < 0 else GREY_A
            z_anims.append(Transform(row[3], math(rf"z = {int(z):+d}" if z else r"z = 0", 26, color).move_to(row[3])))
        self.play(LaggedStart(*z_anims, lag_ratio=0.2))

        # -- Why sample the first moves? -------------------------------------------------
        self.next_slide(notes=(
            "Why sample the first moves at all? The training target pi is the same either way; temperature_moves "
            "only changes which move is played. Without sampling, the agent would play almost the same game every "
            "time: only the Dirichlet noise would make games differ, so the training data would cover few positions. "
            "Sampling the opening makes every game different. Later moves are played greedily, so the games are "
            "still played well. We use 10; AlphaGo Zero sampled the first 30 moves of Go."))
        self.play(FadeOut(VGroup(board, result, counter, rule, rule_texts[current_rule], data_title,
                                 win, *rows.values())))
        why = tex(r"Why sample the first moves?", 40).next_to(heading, DOWN, buff=0.6, aligned_edge=LEFT)
        timeline = VGroup()
        for index in range(len(moves)):
            sampled = moves[index]["sampled"]
            cell = Square(0.5, stroke_width=2, stroke_color=BLACK,
                          fill_color=HIGHLIGHT if sampled else BLUE_C, fill_opacity=0.85)
            cell.add(math(str(index + 1), 22, BLACK).move_to(cell))
            timeline.add(cell)
        timeline.arrange(RIGHT, buff=0.05).move_to(UP * 0.4)
        sampled_brace = Brace(timeline[:TEMPERATURE_MOVES], DOWN, color=GREY_B)
        sampled_text = tex(r"sampled from $\boldsymbol{\pi}$", 28, HIGHLIGHT).next_to(sampled_brace, DOWN, buff=0.1)
        greedy_brace = Brace(timeline[TEMPERATURE_MOVES:], DOWN, color=GREY_B)
        greedy_text = tex(r"most visited", 28, BLUE_C).next_to(greedy_brace, DOWN, buff=0.1)
        caption = tex(r"the moves of this game", 26, GREY_B).next_to(timeline, UP, buff=0.25)
        self.play(FadeIn(why), FadeIn(caption), LaggedStart(*[FadeIn(c) for c in timeline], lag_ratio=0.05))
        self.play(GrowFromCenter(sampled_brace), FadeIn(sampled_text), GrowFromCenter(greedy_brace), FadeIn(greedy_text))
        points = VGroup(
            tex(r"the target $\boldsymbol{\pi}$ is the same either way: only the played move changes", 30),
            tex(r"without sampling, self-play repeats almost the same game", 30),
            tex(r"sampling the opening makes the games, and so the training data, varied", 30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(sampled_text, DOWN, buff=0.7).set_x(0)
        for point in points:
            self.play(FadeIn(point, shift=UP * 0.15))


# Parameter counts of the two networks (connect4.networks.count_parameters)
MLP_PARAMETERS = "171{,}656"
CNN_PARAMETERS = "171{,}178"


def input_planes(state, cell=0.2):
    """The network input: one 6x7 plane for the pieces of the player to move, one for the opponent."""
    planes = VGroup()
    for owner, color in ((state.player, YELLOW_PIECE if state.player == -1 else RED_PIECE),
                         (-state.player, RED_PIECE if state.player == -1 else YELLOW_PIECE)):
        grid = VGroup(*[Square(cell, stroke_width=1, stroke_color=GREY_C,
                               fill_color=color if state.board[r, c] == owner else BLACK, fill_opacity=1)
                        for r in range(6) for c in range(7)])
        grid.arrange_in_grid(rows=6, cols=7, buff=0)
        planes.add(grid)
    return planes


def column_of_dots(n, gap, color=WHITE, radius=0.045):
    return VGroup(*[Dot(radius=radius, color=color) for _ in range(n)]).arrange(DOWN, buff=gap)


def connect(left, right, opacity=0.35):
    """All-to-all connections between two columns of dots."""
    return VGroup(*[Line(a.get_center(), b.get_center(), stroke_width=0.6, color=GREY_B, stroke_opacity=opacity)
                    for a in left for b in right]).set_z_index(-1)


def head_box(label, color):
    frame = RoundedRectangle(width=1.1, height=0.55, corner_radius=0.1, color=color, stroke_width=2)
    return VGroup(frame, math(label, 26).move_to(frame))


class Networks(FastSlide):
    def construct(self):
        state = ConnectFour()
        for move in [3, 3, 2, 4, 4, 2, 5]:
            state = state.play(move)

        # -- Input encoding -----------------------------------------------------------------
        self.next_slide(notes=(
            "Now the two networks I compare. Both get the same input: the board as two 6 by 7 planes, one with the "
            "pieces of the player to move, one with the opponent's pieces. That is 84 numbers, zero or one."))
        heading = tex(r"MLP vs CNN architecture", 40).to_corner(UL, buff=0.5)
        board = Board(state, cell=0.42).move_to(LEFT * 3.6 + DOWN * 0.3)
        planes = input_planes(state, cell=0.3).arrange(RIGHT, buff=0.5).move_to(RIGHT * 2.6 + DOWN * 0.3)
        labels = VGroup(tex(r"player to move", 26, GREY_A).next_to(planes[0], DOWN, buff=0.2),
                        tex(r"opponent", 26, GREY_A).next_to(planes[1], DOWN, buff=0.2))
        arrow = Arrow(board.get_right(), planes.get_left(), buff=0.3, color=GREY_B)
        size = math(r"2 \times 6 \times 7 = 84 \text{ inputs}", 32).next_to(VGroup(planes, labels), DOWN, buff=0.4)
        self.play(FadeIn(heading), FadeIn(board))
        self.play(GrowArrow(arrow), FadeIn(planes), FadeIn(labels))
        self.play(FadeIn(size))

        # -- MLP -----------------------------------------------------------------------------
        self.next_slide(notes=(
            "The MLP flattens the planes into a vector of 84 numbers and passes it through three fully "
            "connected layers of 256 units with ReLU. Two heads: the policy, 7 outputs with a softmax over the "
            "legal columns, and the value, through one more hidden layer of 64 units and a tanh, so it lies "
            "between -1 and +1. About 172 thousand parameters."))
        y_mlp = 1.25
        mlp_title = tex(r"MLP", 34, BLUE_C).move_to([-6.2, y_mlp + 1.25, 0])
        icon_mlp = input_planes(state, cell=0.1).arrange(RIGHT, buff=0.12).move_to([-5.5, y_mlp, 0])
        flat = column_of_dots(12, 0.08).move_to([-3.9, y_mlp, 0])
        hidden = [column_of_dots(8, 0.13).move_to([x, y_mlp, 0]) for x in (-2.8, -1.7, -0.6)]
        heads_mlp = VGroup(head_box(r"\mathbf{p}\ (7)", BLUE_C), head_box(r"v\ (1)", BLUE_C)).arrange(DOWN, buff=0.25)
        heads_mlp.move_to([1.5, y_mlp, 0])
        layer_labels = VGroup(math("84", 22, GREY_B).next_to(flat, DOWN, buff=0.12),
                              *[math("256", 22, GREY_B).next_to(h, DOWN, buff=0.12) for h in hidden])
        mlp_lines = VGroup(connect(flat, hidden[0]), connect(hidden[0], hidden[1]), connect(hidden[1], hidden[2]),
                           connect(hidden[2], VGroup(*[Dot(h.get_left()) for h in heads_mlp])))
        flatten = Arrow(icon_mlp.get_right(), flat.get_left(), buff=0.15, color=GREY_B, stroke_width=3,
                        max_tip_length_to_length_ratio=0.25)
        mlp_count = math(MLP_PARAMETERS + r"\ \text{parameters}", 30, BLUE_C).move_to([4.6, y_mlp, 0])
        self.play(FadeOut(VGroup(board, arrow, labels, size)), ReplacementTransform(planes, icon_mlp),
                  FadeIn(mlp_title))
        self.play(GrowArrow(flatten), FadeIn(flat), FadeIn(layer_labels[0]))
        self.play(LaggedStart(*[AnimationGroup(Create(lines), FadeIn(col), FadeIn(lab))
                                for lines, col, lab in zip(mlp_lines[:3], hidden, layer_labels[1:])], lag_ratio=0.5))
        self.play(Create(mlp_lines[3]), FadeIn(heads_mlp))
        self.play(Write(mlp_count))

        # -- CNN -----------------------------------------------------------------------------
        self.next_slide(notes=(
            "The CNN is a small version of the residual network from AlphaGo Zero. A 3 by 3 convolution with 48 "
            "channels, then four residual blocks: two 3 by 3 convolutions with batch normalisation, plus a skip "
            "connection around them. The policy and value heads first reduce the channels with a 1 by 1 "
            "convolution. The parameter count is almost the same as the MLP's, about 171 thousand. "
            "The expected advantage: a convolution uses the same 3 by 3 filter at every position, so a pattern like "
            "three in a row is learned once and recognised everywhere, while the MLP has to learn it separately at "
            "every position. The CNN also has batch normalisation and skip connections, so convolutions are not "
            "the only difference."))
        y_cnn = -1.75
        cnn_title = tex(r"CNN", 34, ORANGE).move_to([-6.2, y_cnn + 1.35, 0])
        icon_cnn = input_planes(state, cell=0.1).arrange(RIGHT, buff=0.12).move_to([-5.5, y_cnn, 0])

        def feature_stack(n, side, color):
            return VGroup(*[Square(side, stroke_width=1.5, color=color, fill_color=BLACK, fill_opacity=1)
                            .shift((n - 1 - i) * 0.08 * (UP + RIGHT)) for i in range(n)])

        conv = feature_stack(5, 0.75, ORANGE).move_to([-3.75, y_cnn, 0])
        conv_label = tex(r"$3\times3$ conv, 48", 22, GREY_B).next_to(conv, DOWN, buff=0.15)
        blocks = VGroup()
        for i in range(4):
            block = RoundedRectangle(width=0.5, height=1.0, corner_radius=0.08, color=ORANGE, stroke_width=2)
            block.move_to([-2.6 + 0.8 * i, y_cnn, 0])
            skip = CurvedArrow(block.get_corner(UL) + LEFT * 0.12, block.get_corner(UR) + RIGHT * 0.12,
                               angle=-PI / 1.6, color=GREY_B, stroke_width=2, tip_length=0.12)
            blocks.add(VGroup(block, skip))
        blocks_label = tex(r"4 residual blocks", 22, GREY_B).next_to(blocks, DOWN, buff=0.15)
        heads_cnn = VGroup(head_box(r"\mathbf{p}\ (7)", ORANGE), head_box(r"v\ (1)", ORANGE)).arrange(DOWN, buff=0.25)
        heads_cnn.move_to([1.5, y_cnn, 0])
        cnn_arrows = VGroup(
            Arrow(icon_cnn.get_right(), conv.get_left(), buff=0.15, color=GREY_B, stroke_width=3,
                  max_tip_length_to_length_ratio=0.25),
            Arrow(conv.get_right(), blocks.get_left(), buff=0.1, color=GREY_B, stroke_width=3,
                  max_tip_length_to_length_ratio=0.3),
            *[Arrow(blocks.get_right(), h.get_left(), buff=0.12, color=GREY_B, stroke_width=3,
                    max_tip_length_to_length_ratio=0.2) for h in heads_cnn])
        cnn_count = math(CNN_PARAMETERS + r"\ \text{parameters}", 30, ORANGE).move_to([4.6, y_cnn, 0])
        self.play(FadeIn(cnn_title), TransformFromCopy(icon_mlp, icon_cnn))
        self.play(GrowArrow(cnn_arrows[0]), FadeIn(conv), FadeIn(conv_label))
        self.play(GrowArrow(cnn_arrows[1]), LaggedStart(*[FadeIn(b) for b in blocks], lag_ratio=0.3),
                  FadeIn(blocks_label))
        self.play(*[GrowArrow(a) for a in cnn_arrows[2:]], FadeIn(heads_cnn))
        self.play(Write(cnn_count))


class Evaluation(FastSlide):
    def construct(self):
        # -- The four baselines ---------------------------------------------------------------
        heading = tex(r"Evaluation: fixed opponents", 40).to_corner(UL, buff=0.5)

        def card(title, lines):
            text = VGroup(tex(title, 32), *[tex(line, 22, GREY_A) for line in lines]).arrange(DOWN, buff=0.18)
            frame = RoundedRectangle(width=3.1, height=2.6, corner_radius=0.15, color=WHITE, stroke_width=2)
            return VGroup(frame, text.move_to(frame))

        cards = VGroup(
            card(r"Random", [r"plays a random", r"legal move"]),
            card(r"Greedy", [r"wins if it can,", r"else blocks the", r"opponent's win,", r"else random"]),
            card(r"Pure MCTS 100", [r"MCTS without a network:", r"uniform priors,", r"random playouts,",
                                    r"100 simulations"]),
            card(r"Pure MCTS 400", [r"the same with", r"400 simulations"]),
        ).arrange(RIGHT, buff=0.25).move_to(UP * 0.3)
        stronger = Arrow(cards.get_corner(DL) + DOWN * 0.45, cards.get_corner(DR) + DOWN * 0.45, buff=0,
                         color=GREY_B)
        stronger_text = tex(r"stronger", 28, GREY_B).next_to(stronger, DOWN, buff=0.1)
        notes = [
            "To measure strength, our agents play against four fixed opponents that never change during training. "
            "The weakest: a random legal move.",
            "Greedy looks one move ahead: it takes a winning move if there is one, otherwise blocks the opponent's "
            "immediate win, otherwise plays randomly.",
            "Pure MCTS is the same tree search as before, but without a network: all priors are equal, and a "
            "position is evaluated by playing random moves until the game ends. With 100 simulations per move.",
            "And the strongest opponent: pure MCTS with 400 simulations per move.",
        ]
        for i, c in enumerate(cards):
            self.next_slide(notes=notes[i])
            anims = [FadeIn(c, shift=UP * 0.2)]
            if i == 0:
                anims += [FadeIn(heading), GrowArrow(stronger), FadeIn(stronger_text)]
            self.play(*anims)

        # -- The score --------------------------------------------------------------------
        self.next_slide(notes=(
            "The metric is the score: wins count one, draws one half, divided by the number of games. "
            "A score of 0.5 means both agents are equally strong under these conditions."))
        score_heading = tex(r"The score", 40).to_corner(UL, buff=0.5)
        formula = math(r"S = \frac{W + D/2}{N}", 56).move_to(UP * 1.6)
        even = tex(r"$S = 0.5$: equally strong", 30, GREY_A).next_to(formula, DOWN, buff=0.35)
        self.play(FadeOut(cards), FadeOut(stronger), FadeOut(stronger_text),
                  ReplacementTransform(heading, score_heading))
        self.play(Write(formula))
        self.play(FadeIn(even))

        wins, draws, losses = 140, 13, 47  # an example match of 200 games
        self.next_slide(notes=(
            f"Every pairing plays 200 games. In this example: {wins} wins, {draws} draws and {losses} losses give "
            f"a score of {(wins + draws / 2) / 200:.3f}."))
        rng = np.random.default_rng(1)
        outcomes = rng.permutation([1] * wins + [0] * draws + [-1] * losses)
        grid = VGroup(*[Square(0.2, stroke_width=0, fill_opacity=1,
                               fill_color=POSITIVE if o > 0 else GREY_B if o == 0 else NEGATIVE) for o in outcomes])
        grid.arrange_in_grid(rows=8, cols=25, buff=0.05).move_to(DOWN * 0.9)
        tally = math(rf"W = {wins},\quad D = {draws},\quad L = {losses}", 32).next_to(grid, DOWN, buff=0.35)
        result = math(rf"S = \frac{{{wins} + {draws}/2}}{{200}} = {(wins + draws / 2) / 200:.3f}", 36)
        result.next_to(tally, DOWN, buff=0.3)
        self.play(LaggedStart(*[FadeIn(s) for s in grid], lag_ratio=0.01, run_time=1.5))
        self.play(FadeIn(tally))
        self.play(Write(result))

        self.next_slide(notes=(
            "With search, our agents are deterministic: two of them would replay the same game over and over. "
            "So every game starts with four random moves, and every opening is played twice, once with each "
            "colour, so that an unbalanced opening favours neither side. Results are averaged over the three "
            "training seeds, and I show the lowest and highest seed as a range."))
        self.play(FadeOut(VGroup(grid, tally, result, even)), formula.animate.scale(0.7).move_to(UP * 2.1 + RIGHT * 3.6))
        opening = ConnectFour()
        for move in [2, 4, 4, 1]:
            opening = opening.play(move)
        game_a = Board(opening, cell=0.3)
        swapped = ConnectFour()
        swapped.board = -opening.board
        swapped.player = -opening.player
        game_b = Board(swapped, cell=0.3)
        pair = VGroup(game_a, game_b).arrange(RIGHT, buff=0.8).move_to(LEFT * 2.6 + DOWN * 0.5)
        pair_text = tex(r"4 random opening moves, played with both colours", 28, GREY_A).next_to(pair, DOWN, buff=0.3)
        seeds = VGroup(tex(r"200 games per pairing", 28), tex(r"mean over 3 seeds", 28),
                       tex(r"(lowest -- highest seed)", 28, GREY_A)).arrange(DOWN, buff=0.2)
        seeds.move_to(RIGHT * 3.6 + DOWN * 0.5)
        self.play(FadeIn(game_a))
        self.play(TransformFromCopy(game_a, game_b), FadeIn(pair_text))
        self.play(FadeIn(seeds))

        # -- Search vs raw network ---------------------------------------------------------------
        root_state, sims = run_example_search()
        final = sims[-1]["after"]
        visits = np.array([final[(c,)][0] if (c,) in final else 0 for c in range(7)], dtype=float)
        pi = visits / visits.sum()
        priors = np.zeros(7)
        for col, p in ToyNetwork.ROOT_PRIORS.items():
            priors[col] = p

        self.next_slide(notes=(
            "Finally, each network is evaluated in two ways. The raw network plays the move with the highest "
            "prior, without any search. In our example position from before, that is column 2."))
        agent_heading = tex(r"Network + search vs.\ raw network", 40).to_corner(UL, buff=0.5)
        self.play(FadeOut(VGroup(pair, pair_text, seeds, formula)), ReplacementTransform(score_heading, agent_heading))
        board = Board(root_state, cell=0.3).move_to(LEFT * 5.6 + DOWN * 0.4)

        def path(label, y, values, color):
            box = VGroup(RoundedRectangle(width=3.9, height=0.9, corner_radius=0.12, color=WHITE, stroke_width=2),
                         tex(label, 26))
            box[1].move_to(box[0])
            box.move_to([-1.9, y, 0])
            bars = VGroup(*[Rectangle(width=0.22, height=max(1.1 * v, 0.02), stroke_width=0, fill_color=color,
                                      fill_opacity=1) for v in values]).arrange(RIGHT, buff=0.08, aligned_edge=DOWN)
            bars.next_to(box, RIGHT, buff=0.7).align_to(box, DOWN)
            arrows = VGroup(Arrow(board.get_right(), box.get_left(), buff=0.2, color=GREY_B),
                            Arrow(box.get_right(), bars.get_left(), buff=0.15, color=GREY_B))
            best = int(np.argmax(values))
            mark = SurroundingRectangle(bars[best], color=WHITE, buff=0.05)
            return box, bars, arrows, mark, best

        raw = path(r"network", 1.0, priors, BLUE_C)
        searched = path(r"network + MCTS (100 sim.)", -1.8, pi, HIGHLIGHT)
        raw_text = tex(rf"raw agent: column {raw[4]}", 28, BLUE_C).next_to(raw[1], RIGHT, buff=0.35)
        search_text = tex(rf"search agent: column {searched[4]}", 28, HIGHLIGHT).next_to(searched[1], RIGHT, buff=0.35)
        self.play(FadeIn(board))
        self.play(GrowArrow(raw[2][0]), FadeIn(raw[0]), GrowArrow(raw[2][1]), FadeIn(raw[1]))
        self.play(Create(raw[3]), FadeIn(raw_text))

        self.next_slide(notes=(
            "The search agent runs MCTS with 100 simulations, using the same network, and plays the most visited "
            "move: column 3. During evaluation there is no Dirichlet noise and no sampling. "
            "The raw score measures the network alone; the search score measures what AlphaZero actually plays."))
        self.play(GrowArrow(searched[2][0]), FadeIn(searched[0]), GrowArrow(searched[2][1]), FadeIn(searched[1]))
        self.play(Create(searched[3]), FadeIn(search_text))
        settings = tex(r"evaluation: no noise, no sampling, always the most visited move", 28, GREY_A)
        settings.to_edge(DOWN, buff=0.45)
        self.play(FadeIn(settings))


# Final results of the main runs: mean over three seeds, with the lowest and highest seed
HEAD_TO_HEAD = {"with search": (0.655, 0.590, 0.715), "raw networks": (0.708, 0.640, 0.750)}
OPPONENTS = ["random", "greedy", "pure MCTS 100", "pure MCTS 400"]
BASELINE_SCORES = {
    ("MLP", "search"): [(0.997, 0.995, 1.000), (0.929, 0.907, 0.945), (0.753, 0.695, 0.818), (0.522, 0.505, 0.547)],
    ("CNN", "search"): [(0.999, 0.998, 1.000), (0.966, 0.960, 0.973), (0.851, 0.802, 0.885), (0.700, 0.682, 0.725)],
    ("MLP", "raw"): [(0.884, 0.863, 0.905), (0.498, 0.450, 0.555), (0.277, 0.233, 0.345), (0.168, 0.120, 0.198)],
    ("CNN", "raw"): [(0.983, 0.980, 0.988), (0.861, 0.853, 0.875), (0.630, 0.578, 0.677), (0.448, 0.422, 0.490)],
}
TRAINING_HOURS = {"MLP": 1.16, "CNN": 4.0}
NET_COLORS = {"MLP": BLUE_C, "CNN": ORANGE}


class Results(FastSlide):
    def construct(self):
        heading = tex(r"MLP vs CNN: results", 40).to_corner(UL, buff=0.5)

        # -- Head to head ---------------------------------------------------------------------
        self.next_slide(notes=(
            "Now the first research question. The CNN and the MLP played each other directly: every CNN seed "
            "against every MLP seed, 200 games each. With search, the CNN scores 0.655 against the MLP. "
            "The bar shows the mean, the line the lowest and highest seed: all above 0.5."))
        x0, length = -3.0, 8.0

        def x_of(s):
            return x0 + length * s

        axis = NumberLine(x_range=[0, 1, 0.25], length=length, include_numbers=True, font_size=24, color=GREY_B)
        axis.move_to([x0 + length / 2, -0.9, 0])
        even = DashedLine([x_of(0.5), 2.0, 0], [x_of(0.5), axis.get_y(), 0], color=GREY_B, stroke_width=2)
        even_text = tex(r"even", 24, GREY_B).next_to(even, UP, buff=0.08)
        caption = tex(r"score of the CNN against the MLP", 30, GREY_A).next_to(axis, DOWN, buff=0.5)
        self.play(FadeIn(heading), Create(axis), Create(even), FadeIn(even_text), FadeIn(caption))
        rows = VGroup()
        for i, (name, (mean, low, high)) in enumerate(HEAD_TO_HEAD.items()):
            y = 1.2 - 1.2 * i
            bar = Rectangle(width=length * mean, height=0.55, stroke_width=0, fill_color=ORANGE, fill_opacity=0.85)
            bar.move_to([x0, y, 0], aligned_edge=LEFT)
            whisker = VGroup(Line([x_of(low), y, 0], [x_of(high), y, 0], color=WHITE, stroke_width=3),
                             *[Line([x_of(v), y - 0.15, 0], [x_of(v), y + 0.15, 0], color=WHITE, stroke_width=3)
                               for v in (low, high)])
            label = tex(name, 30).next_to([x0, y, 0], LEFT, buff=0.3)
            value = math(f"{mean:.3f}", 32).next_to(whisker, RIGHT, buff=0.2)
            rows.add(VGroup(label, bar, whisker, value))
            if i:
                self.next_slide(notes=(
                    "Without search, when both networks play their highest prior, the gap is even larger: 0.708. "
                    "The search makes up for part of the MLP's weaker network."))
            self.play(FadeIn(label), GrowFromEdge(bar, LEFT))
            self.play(Create(whisker), FadeIn(value))

        # -- Against the fixed opponents --------------------------------------------------------------
        self.next_slide(notes=(
            "Against the fixed opponents the picture is the same. With search, both beat random and greedy almost "
            "always. Against pure MCTS with 100 simulations, the MLP scores 0.75 and the CNN 0.85; against "
            "400 simulations, the MLP is roughly even, while the CNN reaches 0.70."))
        base_y, height = -2.7, 4.2
        xs = [-4.8, -1.6, 1.6, 4.8]

        def y_of(s):
            return base_y + height * s

        def bars(mode):
            group = VGroup()
            for net, dx in (("MLP", -0.42), ("CNN", 0.42)):
                for x, (mean, low, high) in zip(xs, BASELINE_SCORES[(net, mode)]):
                    bar = Rectangle(width=0.78, height=height * mean, stroke_width=0, fill_color=NET_COLORS[net],
                                    fill_opacity=0.9)
                    bar.move_to([x + dx, base_y, 0], aligned_edge=DOWN)
                    whisker = Line([x + dx, y_of(low), 0], [x + dx, y_of(high), 0], color=WHITE, stroke_width=2.5)
                    value = math(f"{mean:.2f}", 24).next_to([x + dx, y_of(high), 0], UP, buff=0.08)
                    group.add(VGroup(bar, whisker, value))
            return group

        floor = Line([-6.6, base_y, 0], [6.6, base_y, 0], color=GREY_B)
        half = DashedLine([-6.6, y_of(0.5), 0], [6.6, y_of(0.5), 0], color=GREY_B, stroke_width=1.5)
        half_text = math("0.5", 24, GREY_B).next_to(half, LEFT, buff=0.1)
        names = VGroup(*[tex(o, 28).move_to([x, base_y - 0.35, 0]) for o, x in zip(OPPONENTS, xs)])
        legend = VGroup(*[VGroup(Square(0.25, stroke_width=0, fill_color=c, fill_opacity=1), tex(n, 28))
                          .arrange(RIGHT, buff=0.15) for n, c in NET_COLORS.items()]).arrange(RIGHT, buff=0.5)
        legend.to_corner(UR, buff=0.55)
        mode = tex(r"network + search", 30, HIGHLIGHT).next_to(legend, DOWN, buff=0.2).align_to(legend, RIGHT)
        search_bars = bars("search")
        self.play(FadeOut(VGroup(axis, even, even_text, caption, rows)), FadeIn(floor), FadeIn(names),
                  FadeIn(half), FadeIn(half_text), FadeIn(legend), FadeIn(mode))
        self.play(LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in search_bars], lag_ratio=0.05))
        self.play(*[FadeIn(VGroup(b[1], b[2])) for b in search_bars])

        self.next_slide(notes=(
            "Without search, the scores drop, the MLP's much more: it is only even with the greedy agent and "
            "clearly loses to pure MCTS, while the raw CNN still beats greedy and is close to even against pure "
            "MCTS with 400 simulations. The outlines show the scores with search."))
        ghosts = VGroup(*[b[0].copy().set_fill(opacity=0).set_stroke(GREY_B, 1.5) for b in search_bars])
        raw_bars = bars("raw")
        self.add(ghosts)
        self.play(*[Transform(a, b) for a, b in zip(search_bars, raw_bars)],
                  Transform(mode, tex(r"raw network", 30, HIGHLIGHT).move_to(mode, aligned_edge=RIGHT)), run_time=1.5)

        # -- Training time --------------------------------------------------------------------------
        self.next_slide(notes=(
            "The price: on our CPU, a CNN run took about 4 hours, an MLP run about 1.2 hours, because every "
            "convolution weight is applied at all 42 positions. The CNN reaches the MLP's final level after about "
            "20 to 30 iterations, so it may be the better choice even for the same training time. "
            "The timings come from a shared machine, so they are approximate."))
        self.play(FadeOut(VGroup(search_bars, ghosts, floor, names, half, half_text, mode)))
        time_rows = VGroup()
        for i, (net, hours) in enumerate(TRAINING_HOURS.items()):
            y = 0.8 - 1.3 * i
            bar = Rectangle(width=1.8 * hours, height=0.7, stroke_width=0, fill_color=NET_COLORS[net], fill_opacity=0.9)
            bar.move_to([-3.6, y, 0], aligned_edge=LEFT)
            label = tex(net, 32, NET_COLORS[net]).next_to(bar, LEFT, buff=0.3)
            value = tex(f"{hours:.2f} h" if hours < 2 else f"{hours:.0f} h", 32).next_to(bar, RIGHT, buff=0.25)
            time_rows.add(VGroup(label, bar, value))
        time_caption = tex(r"training time per run (100 iterations, CPU)", 30, GREY_A).move_to(DOWN * 2.0)
        self.play(*[FadeIn(r[0]) for r in time_rows], *[GrowFromEdge(r[1], LEFT) for r in time_rows],
                  FadeIn(time_caption))
        self.play(*[FadeIn(r[2]) for r in time_rows])


# Sweep results: (mean, lowest seed, highest seed) against pure MCTS 100 and pure MCTS 400.
# The main value of each hyperparameter is the main run, so it repeats the results above.
MAIN = {"MLP": ((0.753, 0.695, 0.818), (0.522, 0.505, 0.547)),
        "CNN": ((0.851, 0.802, 0.885), (0.700, 0.682, 0.725))}
SWEEP_RESULTS = [
    {"name": r"temperature\_moves", "values": ["0", "5", "10", "20"], "main": "10",
     "MLP": {"0": ((0.508, 0.470, 0.530), (0.328, 0.278, 0.360)),
             "5": ((0.650, 0.593, 0.690), (0.464, 0.400, 0.522)),
             "20": ((0.725, 0.710, 0.745), (0.492, 0.482, 0.502))},
     "CNN": {"0": ((0.736, 0.728, 0.743), (0.492, 0.448, 0.550)),
             "5": ((0.827, 0.805, 0.870), (0.620, 0.595, 0.637)),
             "20": ((0.853, 0.825, 0.882), (0.692, 0.672, 0.723))},
     "takeaway": r"0 and 5 are worse, most for the MLP; 20 is closer to the main runs"},
    {"name": r"c\_puct", "values": ["0.5", "1.5", "4"], "main": "1.5",
     "MLP": {"0.5": ((0.633, 0.588, 0.680), (0.473, 0.445, 0.525)),
             "4": ((0.730, 0.700, 0.755), (0.524, 0.485, 0.555))},
     "CNN": {"0.5": ((0.759, 0.723, 0.780), (0.623, 0.600, 0.637)),
             "4": ((0.823, 0.767, 0.875), (0.669, 0.640, 0.700))},
     "takeaway": r"0.5 is worse for both; 4 is closer to the main runs"},
    {"name": r"simulations", "values": ["25", "50", "100", "200"], "main": "100",
     "MLP": {"25": ((0.690, 0.675, 0.718), (0.466, 0.435, 0.485)),
             "50": ((0.742, 0.698, 0.767), (0.481, 0.460, 0.507)),
             "200": ((0.714, 0.690, 0.738), (0.471, 0.412, 0.515))},
     "CNN": {"25": ((0.825, 0.797, 0.863), (0.635, 0.603, 0.688)),
             "50": ((0.829, 0.797, 0.848), (0.657, 0.613, 0.698)),
             "200": ((0.848, 0.818, 0.865), (0.690, 0.647, 0.718))},
     "takeaway": r"scores change by at most about 0.06; most seed ranges overlap"},
]
SWEEP_NOTES = [
    ("Temperature, against pure MCTS 100. Less exploration is worse: without sampling, temperature_moves 0, "
     "the MLP drops from 0.75 to 0.51, the CNN from 0.85 to 0.74, and 5 is also lower. The effect is larger for "
     "the MLP. More sampling, 20, gives results closer to the main runs: slightly lower for the MLP, about the "
     "same for the CNN.",
     "Against pure MCTS 400 the pattern is the same: temperature 0 is clearly the worst for both networks."),
    ("c_puct: the small value, 0.5, means less exploration in the tree, and it is worse for both networks, "
     "by about 0.1. The larger value, 4, gives results closer to the main runs, slightly lower but within "
     "the seed ranges.",
     "Against pure MCTS 400: again 0.5 is the weakest setting."),
    ("The number of simulations during training: the scores change by at most about 0.06, and most seed ranges "
     "overlap with those of the main runs.",
     "Against pure MCTS 400, the only clear difference is the MLP trained with 25 simulations, which scores lower."),
]


class Sweeps(FastSlide):
    """The overview of the sweeps, then the charts for temperature_moves and c_puct."""

    SHOWN = (0, 1)  # indices into SWEEP_RESULTS
    OVERVIEW = False

    def construct(self):
        heading = tex(r"Hyperparameter sweeps", 40).to_corner(UL, buff=0.5)
        if self.OVERVIEW:
            rows, setup = self.overview(heading)
        self.charts(heading, rows if self.OVERVIEW else None, setup if self.OVERVIEW else None)

    def overview(self, heading):
        """What was swept."""
        self.next_slide(notes=(
            "The second research question: how much do the exploration and search settings matter? "
            "We changed one hyperparameter at a time, for both networks, with three seeds each. "
            "The main runs use the highlighted values. All agents are evaluated the same way, with 100 simulations "
            "and c_puct 1.5, so differences come from training."))
        rows = VGroup()
        for sweep in SWEEP_RESULTS:
            name = tex(r"\texttt{" + sweep["name"] + "}", 32)
            values = VGroup(*[tex(v, 32, HIGHLIGHT if v == sweep["main"] else GREY_A) for v in sweep["values"]])
            values.arrange(RIGHT, buff=0.6)
            rows.add(VGroup(name, values))
        for row in rows:
            row[1].next_to(row[0], RIGHT, buff=0.8)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.55)
        for row in rows:  # line up the value columns
            row[1].align_to(rows[0][1], LEFT)
        rows.move_to(UP * 0.3)
        setup = tex(r"one at a time $\cdot$ both networks $\cdot$ 3 seeds each $\cdot$ "
                    r"evaluated with 100 simulations", 28, GREY_A).next_to(rows, DOWN, buff=0.7)
        self.play(FadeIn(heading), LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in rows], lag_ratio=0.3))
        self.play(FadeIn(setup))
        return rows, setup

    def charts(self, heading, rows, setup):
        """One chart per sweep in SHOWN, against pure MCTS 100 and then 400."""
        x_left, width, base_y, height = -5.0, 9.8, -2.6, 3.9
        ranges = [(0.45, 0.92), (0.25, 0.75)]  # score range shown against pure MCTS 100 and 400
        opponent_names = [r"vs.\ pure MCTS 100", r"vs.\ pure MCTS 400"]

        def axis(opponent):
            lo, hi = ranges[opponent]

            def y_of(s):
                return base_y + height * (s - lo) / (hi - lo)

            group = VGroup(Line([x_left, base_y, 0], [x_left, base_y + height, 0], color=GREY_B))
            ticks = [round(v, 1) for v in np.arange(0.3, 1.0, 0.1) if lo <= v <= hi]
            for v in ticks:
                group.add(Line([x_left - 0.08, y_of(v), 0], [x_left, y_of(v), 0], color=GREY_B),
                          math(f"{v:.1f}", 22, GREY_B).next_to([x_left - 0.1, y_of(v), 0], LEFT, buff=0.1),
                          DashedLine([x_left, y_of(v), 0], [x_left + width, y_of(v), 0], color=GREY_D,
                                     stroke_width=1))
            return group, y_of

        def series(sweep, opponent, y_of):
            values = sweep["values"]
            xs = [x_left + width * (k + 0.5) / len(values) for k in range(len(values))]
            group = VGroup()
            for net, dx in (("MLP", -0.18), ("CNN", 0.18)):
                points = [MAIN[net][opponent] if v == sweep["main"] else sweep[net][v][opponent] for v in values]
                color = NET_COLORS[net]
                marks = VGroup()
                for x, (mean, low, high) in zip(xs, points):
                    marks.add(VGroup(Line([x + dx, y_of(low), 0], [x + dx, y_of(high), 0], color=color, stroke_width=3),
                                     Dot([x + dx, y_of(mean), 0], radius=0.08, color=color)))
                links = VGroup(*[Line(marks[k][1].get_center(), marks[k + 1][1].get_center(), color=color,
                                      stroke_width=2, stroke_opacity=0.6) for k in range(len(points) - 1)])
                group.add(VGroup(links, marks))
            labels = VGroup(*[tex(v, 30, HIGHLIGHT if v == sweep["main"] else WHITE).move_to([x, base_y - 0.35, 0])
                              for x, v in zip(xs, values)])
            return group, labels

        legend = VGroup(*[VGroup(Dot(color=c), tex(n, 28)).arrange(RIGHT, buff=0.15) for n, c in NET_COLORS.items()])
        legend.arrange(RIGHT, buff=0.5).to_corner(UR, buff=0.55)
        opponent_label = tex(opponent_names[0], 28, GREY_A).next_to(legend, DOWN, buff=0.2).align_to(legend, RIGHT)

        current = None
        for i in self.SHOWN:
            sweep = SWEEP_RESULTS[i]
            title = tex(r"\texttt{" + sweep["name"] + "}", 34).move_to([x_left, base_y + height + 0.85, 0],
                                                                         aligned_edge=LEFT)
            takeaway = tex(sweep["takeaway"], 28, GREY_A).next_to(title, DOWN, buff=0.15, aligned_edge=LEFT)
            for opponent in (0, 1):
                self.next_slide(notes=SWEEP_NOTES[i][opponent])
                ax, y_of = axis(opponent)
                points, labels = series(sweep, opponent, y_of)
                new_label = tex(opponent_names[opponent], 28, GREY_A).move_to(opponent_label, aligned_edge=RIGHT)
                if current is None:  # first chart: replace the overview, or start the slide
                    start = [FadeOut(rows), FadeOut(setup)] if rows is not None else [FadeIn(heading)]
                    self.play(*start, FadeIn(legend), FadeIn(opponent_label), FadeIn(ax), FadeIn(title),
                              FadeIn(labels))
                    self.play(LaggedStart(*[Create(s) for s in points], lag_ratio=0.4), run_time=1.5)
                    self.play(FadeIn(takeaway))
                    current = (ax, points, labels, title, takeaway)
                elif opponent == 1:  # same sweep, the stronger opponent
                    self.play(Transform(current[0], ax), Transform(current[1], points),
                              Transform(opponent_label, new_label))
                else:  # next sweep
                    self.play(FadeOut(VGroup(*current)))
                    self.play(Transform(opponent_label, new_label), FadeIn(ax), FadeIn(title), FadeIn(labels))
                    self.play(LaggedStart(*[Create(s) for s in points], lag_ratio=0.4), run_time=1.5)
                    self.play(FadeIn(takeaway))
                    current = (ax, points, labels, title, takeaway)


class SweepsOverview(Sweeps):
    """Only the overview of what was swept."""

    SHOWN = ()
    OVERVIEW = True


class SweepsSimulations(Sweeps):
    """The chart for the number of simulations, after the exploration slide."""

    SHOWN = (2,)
    OVERVIEW = False


class ExplorationIntro(FastSlide):
    """The idea of exploration vs exploitation and our two settings for it, before the results."""

    def construct(self):
        heading = tex(r"Exploration vs exploitation", 40).to_corner(UL, buff=0.5)
        rng = np.random.default_rng(3)

        # -- The two ideas ------------------------------------------------------------------------
        self.next_slide(notes=(
            "Two of the settings we swept control the balance between exploitation and exploration. Exploitation "
            "means choosing what looks best right now. Exploration means also trying moves that currently look "
            "worse, to find out whether they are better than expected and to see new positions."))
        pi = np.array([0.04, 0.10, 0.18, 0.45, 0.15, 0.05, 0.03])

        def bars(color):
            group = VGroup(*[Rectangle(width=0.28, height=max(1.6 * p, 0.03), stroke_width=0, fill_color=color,
                                       fill_opacity=1) for p in pi]).arrange(RIGHT, buff=0.1, aligned_edge=DOWN)
            return group

        exploit_bars = bars(GREY_B).move_to(LEFT * 3.4 + UP * 0.9)
        explore_bars = bars(GREY_B).move_to(RIGHT * 3.4 + UP * 0.9)
        best = int(np.argmax(pi))
        exploit_mark = SurroundingRectangle(exploit_bars[best], color=HIGHLIGHT, buff=0.06)
        explore_marks = VGroup(*[SurroundingRectangle(explore_bars[c], color=HIGHLIGHT, buff=0.06)
                                 for c in (1, 2, 3, 4)])
        exploit_text = VGroup(tex(r"exploitation", 34, HIGHLIGHT), tex(r"choose what looks best now", 28, GREY_A))
        explore_text = VGroup(tex(r"exploration", 34, HIGHLIGHT),
                              tex(r"also try moves that look worse,", 28, GREY_A),
                              tex(r"to find better ones and see new positions", 28, GREY_A))
        for text, anchor in ((exploit_text, exploit_bars), (explore_text, explore_bars)):
            text.arrange(DOWN, buff=0.15).next_to(anchor, DOWN, buff=0.45)
        self.play(FadeIn(heading), FadeIn(exploit_bars), FadeIn(explore_bars))
        self.play(Create(exploit_mark), FadeIn(exploit_text))
        self.play(LaggedStart(*[Create(m) for m in explore_marks], lag_ratio=0.2), FadeIn(explore_text))

        # -- Our two knobs ---------------------------------------------------------------------------
        self.next_slide(notes=(
            "In our pipeline, two of the settings we swept control this balance. temperature_moves decides how "
            "many moves of a self-play game are sampled instead of played greedily, so it controls how varied the "
            "games are. c_puct decides how much the search looks at moves with few visits instead of the ones with "
            "the best Q. More of either means more exploration."))
        knobs = VGroup(
            VGroup(tex(r"\texttt{temperature\_moves}", 30), tex(r"which moves are played: how varied the games are",
                                                                 28, GREY_A)),
            VGroup(tex(r"\texttt{c\_puct}", 30), tex(r"which moves the search looks at", 28, GREY_A)),
        )
        for knob in knobs:
            knob.arrange(RIGHT, buff=0.5)
        knobs.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        for knob in knobs:
            knob[1].align_to(knobs[0][1], LEFT)
        more = tex(r"higher values $\Rightarrow$ more exploration", 28, HIGHLIGHT)
        knob_group = VGroup(knobs, more).arrange(DOWN, buff=0.35).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(knobs[0]), FadeIn(knobs[1]))
        self.play(FadeIn(more))



class Exploration(FastSlide):
    """How exploration shows in the results, after the temperature_moves and c_puct charts."""

    def construct(self):
        heading = tex(r"Exploration vs exploitation", 40).to_corner(UL, buff=0.5)
        self.next_slide(notes=(
            "What did the sweeps show? Less exploration, temperature_moves 0 or 5 and c_puct 0.5, gave worse "
            "results for both networks, and the effect was larger for the MLP. More exploration, 20 and 4, gave "
            "results closer to the main runs."))
        self.play(FadeIn(heading))
        less = VGroup(tex(r"less exploration", 32, HIGHLIGHT),
                      tex(r"\texttt{temperature\_moves} 0, 5 $\cdot$ \texttt{c\_puct} 0.5", 28),
                      tex(r"worse for both networks, most for the MLP", 28, GREY_A)).arrange(DOWN, buff=0.15)
        more_exp = VGroup(tex(r"more exploration", 32, HIGHLIGHT),
                          tex(r"\texttt{temperature\_moves} 20 $\cdot$ \texttt{c\_puct} 4", 28),
                          tex(r"closer to the main runs", 28, GREY_A)).arrange(DOWN, buff=0.15)
        summary = VGroup(less, more_exp).arrange(RIGHT, buff=1.6).move_to(UP * 1.6)
        self.play(FadeIn(less))
        self.play(FadeIn(more_exp))

        # -- Why less exploration hurts --------------------------------------------------------------
        self.next_slide(notes=(
            "A likely reason is the variety of the training data. Without sampled moves, self-play produces many "
            "similar or equal games, so the data covers few positions. A small c_puct concentrates the search on "
            "the network's preferred moves, so the search can correct the network's mistakes less. And since our "
            "evaluation starts from random openings, networks trained on less varied games may meet unfamiliar "
            "positions there."))

        reasons = VGroup(
            tex(r"less sampling: many similar games, few positions in the data", 30),
            tex(r"small \texttt{c\_puct}: the search corrects the network's mistakes less", 30),
            tex(r"random-opening evaluation: unfamiliar positions", 30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(DOWN * 0.9)
        why = tex(r"why less exploration hurts (likely):", 30, GREY_A).next_to(reasons, UP, buff=0.4, aligned_edge=LEFT)
        self.play(FadeIn(why))
        self.play(LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in reasons], lag_ratio=0.4))

        # -- Why the MLP suffers more --------------------------------------------------------------------
        self.next_slide(notes=(
            "The MLP suffers more from reduced exploration, which fits its lack of weight sharing: it cannot "
            "transfer what it learned in one position to similar positions, so it depends more on varied data."))
        mlp = tex(r"MLP suffers more: no weight sharing $\Rightarrow$ needs more varied positions", 28, BLUE_C)
        mlp.next_to(reasons, DOWN, buff=0.5, aligned_edge=LEFT)
        self.play(FadeIn(mlp, shift=UP * 0.1))


class SimulationsDiscussion(FastSlide):
    def construct(self):
        heading = tex(r"Why don't more simulations help?", 40).to_corner(UL, buff=0.5)

        def box(text, color=WHITE, size=28):
            label = tex(text, size)
            frame = RoundedRectangle(width=label.width + 0.5, height=label.height + 0.45, corner_radius=0.12,
                                     color=color, stroke_width=2)
            return VGroup(frame, label.move_to(frame))

        def chain(texts, y, color=WHITE, size=28, buff=0.55):
            boxes = VGroup(*[box(s, color, size) for s in texts]).arrange(RIGHT, buff=buff).move_to([0, y, 0])
            arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.08, color=GREY_B, stroke_width=3,
                                    max_tip_length_to_length_ratio=0.3) for a, b in zip(boxes[:-1], boxes[1:])])
            return VGroup(boxes, arrows)

        # -- Expectation and observation ---------------------------------------------------------
        self.next_slide(notes=(
            "This is the surprising result. AlphaZero relies on the search to improve its training targets, so we "
            "expected more simulations to give better targets and a stronger network. But the scores changed by "
            "at most about 0.06."))
        expected = chain([r"more simulations", r"better targets $\boldsymbol{\pi}$", r"stronger network"], 2.0)
        expected_label = tex(r"expected:", 28, GREY_A).next_to(expected, LEFT, buff=0.35)
        observed = tex(r"observed: scores change by at most about 0.06", 30, HIGHLIGHT)
        observed.next_to(expected, DOWN, buff=0.4)
        self.play(FadeIn(heading), FadeIn(expected_label),
                  LaggedStart(*[FadeIn(m) for m in [expected[0][0], expected[1][0], expected[0][1],
                                                    expected[1][1], expected[0][2]]], lag_ratio=0.3))
        self.play(FadeIn(observed))

        # -- Few legal moves ------------------------------------------------------------------------
        self.next_slide(notes=(
            "One explanation is that Connect Four only needs a few simulations. There are at most 7 legal moves, "
            "so even 25 simulations can visit each move at the root several times. Additional simulations may "
            "change the search distribution only little."))
        board = Board(ConnectFour(), cell=0.22)
        lines = VGroup(tex(r"at most 7 legal moves", 30),
                       tex(r"even 25 simulations can visit each child of the root several times", 30),
                       tex(r"$\Rightarrow$ more simulations may change $\boldsymbol{\pi}$ only little", 30, GREY_A))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        few_moves = VGroup(board, lines).arrange(RIGHT, buff=0.6).move_to(DOWN * 1.0)
        self.play(FadeIn(board), FadeIn(lines[0]))
        self.play(FadeIn(lines[1]))
        self.play(FadeIn(lines[2]))

        # -- The slight drop at 200 -----------------------------------------------------------------
        self.next_slide(notes=(
            "The slightly lower scores for 200 simulations lie within the variation between seeds, so they may be "
            "noise. If they are real, a possible reason is reduced exploration: with more simulations, a larger share "
            "of the visits goes to the best-looking moves, because the exploration term shrinks as the visit counts "
            "grow. The other moves are still visited, but pi gets sharper. Sampling moves from this sharper "
            "distribution then picks the top move more often and "
            "produces less varied games, similar to a lower temperature_moves. We did not measure how varied the "
            "games are, so this remains a hypothesis."))
        drop = tex(r"slightly lower at 200: within the seed ranges, maybe noise. If real:", 30).move_to(UP * 0.0)
        hypothesis = chain([r"more simulations", r"sharper $\boldsymbol{\pi}$",
                            r"top move sampled more often", r"less varied games"], -1.0, size=24, buff=0.4)
        like = VGroup(tex(r"like a lower \texttt{temperature\_moves}", 26, GREY_A),
                      tex(r"a hypothesis: game variety was not measured", 26, GREY_A))
        like.arrange(DOWN, buff=0.12).next_to(hypothesis, DOWN, buff=0.35)
        self.play(FadeOut(few_moves), FadeIn(drop))
        self.play(LaggedStart(*[FadeIn(m) for m in [hypothesis[0][0], hypothesis[1][0], hypothesis[0][1],
                                                    hypothesis[1][1], hypothesis[0][2], hypothesis[1][2],
                                                    hypothesis[0][3]]], lag_ratio=0.25))
        self.play(FadeIn(like))

        # -- Consequence -----------------------------------------------------------------------------
        self.next_slide(notes=(
            "Fewer simulations gave similar performance at a lower cost. So with a fixed compute budget, "
            "fewer simulations may be a good trade-off between compute and performance."))
        budget = VGroup(tex(r"fewer simulations: similar performance, but cheaper", 30),
                        tex(r"$\Rightarrow$ with a fixed compute budget, fewer simulations may be a good trade-off",
                            30, HIGHLIGHT)).arrange(DOWN, buff=0.2).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(budget[0]))
        self.play(FadeIn(budget[1]))



class Conclusion(FastSlide):
    def construct(self):
        heading = tex(r"Key findings", 40).to_corner(UL, buff=0.5)
        takeaways = [
            (r"The CNN clearly beats an MLP of the same size",
             [r"0.655 with search, 0.708 without,", r"at about 3.5 times the training time"], ORANGE,
             "First: in the same pipeline and with the same number of parameters, the CNN clearly outperforms the "
             "MLP: 0.655 with search and 0.708 without. The price is about 3.5 times the training time."),
            (r"Exploration matters",
             [r"less exploration (\texttt{temperature\_moves} 0, 5; \texttt{c\_puct} 0.5) is worse,",
              r"most for the MLP"],
             HIGHLIGHT,
             "Second: the exploration settings matter. With less exploration, fewer sampled moves or a smaller "
             "c_puct, both networks get worse, the MLP the most."),
            (r"More simulations did not help",
             [r"scores changed by at most about 0.06:", r"fewer simulations may be a good trade-off"], BLUE_C,
             "Third: more simulations during training did not help: the scores changed by at most about 0.06. "
             "With at most 7 legal moves, a small search may already be enough, so fewer simulations may be a good "
             "trade-off for a fixed compute budget."),
        ]
        rows = VGroup()
        for i, (title, detail, color, _) in enumerate(takeaways):
            badge = VGroup(Circle(radius=0.3, color=color, fill_color=color, fill_opacity=1),
                           tex(str(i + 1), 30, BLACK))
            badge[1].move_to(badge[0])
            text = VGroup(tex(title, 34), *[tex(line, 26, GREY_A) for line in detail])
            text.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            rows.add(VGroup(badge, text).arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to(DOWN * 0.3)
        for i, row in enumerate(rows):
            self.next_slide(notes=takeaways[i][3])
            anims = [FadeIn(row, shift=RIGHT * 0.2)]
            if i == 0:
                anims.append(FadeIn(heading))
            self.play(*anims)

        # -- Thank you --------------------------------------------------------------------------------
        self.next_slide(notes="Thank you. I'm happy to take questions.")
        state = ConnectFour()
        for move in [3, 3, 2, 4, 4, 2, 5]:
            state = state.play(move)
        board = Board(state, cell=0.45).move_to(RIGHT * 3.3 + DOWN * 0.2)
        thanks = VGroup(tex(r"Thank you!", 60), tex(r"Questions?", 40, HIGHLIGHT),
                        tex(r"github.com/julian-al-03/Connect-Four-RL", 26, GREY_B))
        thanks.arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(LEFT * 3.0 + DOWN * 0.2)
        self.play(FadeOut(rows), FadeOut(heading))
        self.play(FadeIn(thanks[0]), FadeIn(board))
        self.play(FadeIn(thanks[1]), FadeIn(thanks[2]))
