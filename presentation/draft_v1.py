"""Slides for the talk "Comparing an MLP and a CNN for Connect Four using the AlphaZero approach".

Each class is one section of the talk; render and present them in the order of SCENES
(see README.md). Speaker notes are attached to every slide with next_slide(notes=...).
"""
import os
from pathlib import Path

import numpy as np
from manim import *
from manim_slides import Slide

SCENES = [
    "Title", "Questions", "Loop", "Search", "Exploration", "Training", "Networks", "Setup",
    "Evaluation", "HeadToHead", "Baselines", "Sweeps", "Interpretation", "Dynamics", "Fresh",
    "Outlook", "Conclusion",
]

# ---------------------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------------------
BG = "#0f1117"
FG = "#e8eaed"
MUTED = "#9aa0a6"
PANEL = "#1a1d26"
MLP_C = "#4c8ef0"   # same hues as the report figures, lightened for the dark background
CNN_C = "#f07a45"
ACCENT = "#f2c14e"
GOOD = "#3ccf91"
BAD = "#e5484d"
BOARD_C = "#1d3f9e"
P1 = "#e5484d"      # first player
P2 = "#f2c14e"      # second player
FONT = "Avenir Next"
CODE_FONT = "Menlo"
FIGURES = Path(os.environ.get("FIGURES_DIR", Path(__file__).parent / "figures"))

config.background_color = BG


def T(text, size=28, color=FG, **kwargs):
    """Plain text in the talk's font."""
    return Text(text, font=FONT, font_size=size, color=color, **kwargs)


def code(text, size=26, color=ACCENT):
    """A hyperparameter name in monospace."""
    return Text(text, font=CODE_FONT, font_size=size, color=color)


def M(tex, size=36, color=FG):
    return MathTex(tex, font_size=size, color=color)


def bullets(items, size=26, buff=0.3, dot_color=ACCENT):
    """Bulleted list; use \\n inside an item for a manual line break."""
    rows = VGroup()
    for item in items:
        text = item if isinstance(item, Mobject) else T(item, size)
        dot = Dot(radius=0.055, color=dot_color)
        dot.next_to(text, LEFT, buff=0.22).align_to(text, UP).shift(DOWN * 0.13)
        rows.add(VGroup(dot, text))
    return rows.arrange(DOWN, aligned_edge=LEFT, buff=buff)


def panel(width, height, color=MUTED):
    return RoundedRectangle(width=width, height=height, corner_radius=0.15, stroke_color=color,
                            stroke_width=1.5, fill_color=PANEL, fill_opacity=1)


def figure(name, width):
    """A figure from the report on a white card, or a placeholder if it is missing."""
    path = FIGURES / name
    if path.exists():
        img = ImageMobject(str(path)).scale_to_fit_width(width)
        card = RoundedRectangle(width=img.width + 0.3, height=img.height + 0.3, corner_radius=0.12,
                                stroke_width=0, fill_color=WHITE, fill_opacity=1).move_to(img)
        return Group(card, img)
    box = RoundedRectangle(width=width, height=width * 0.4, corner_radius=0.12, stroke_color=MUTED,
                           stroke_width=1.5)
    return VGroup(box, T(f"missing: figures/{name}", 22, MUTED).move_to(box))


def range_dot(x, mean, low, high, y_of, color, radius=0.08):
    """A mean marker with a vertical line from the lowest to the highest seed."""
    line = Line([x, y_of(low), 0], [x, y_of(high), 0], color=color, stroke_width=3)
    caps = VGroup(*[Line([x - 0.07, y_of(v), 0], [x + 0.07, y_of(v), 0], color=color, stroke_width=3)
                    for v in (low, high)])
    dot = Dot([x, y_of(mean), 0], radius=radius, color=color)
    return VGroup(line, caps, dot)


class Board(VGroup):
    """A Connect Four board; pieces can be placed instantly or dropped with an animation."""

    PAD = 0.3  # border around the holes, in cells

    def __init__(self, cell=0.5, **kwargs):
        super().__init__(**kwargs)
        self.heights = [0] * 7
        self.frame = RoundedRectangle(width=(7 + self.PAD) * cell, height=(6 + self.PAD) * cell,
                                      corner_radius=0.2 * cell, stroke_width=0, fill_color=BOARD_C,
                                      fill_opacity=1)
        self.holes = VGroup(*[self._disc(BG).move_to(self.pos(r, c)) for r in range(6) for c in range(7)])
        self.pieces = VGroup()
        self.add(self.frame, self.holes, self.pieces)

    @property
    def cell(self):
        return self.frame.width / (7 + self.PAD)

    def pos(self, row, col):
        """Centre of a cell; row 0 is the top row."""
        return self.frame.get_center() + RIGHT * (col - 3) * self.cell + UP * (2.5 - row) * self.cell

    def _disc(self, color):
        return Circle(radius=0.38 * self.cell, stroke_width=0, fill_color=color, fill_opacity=1)

    def _next_row(self, col):
        row = 5 - self.heights[col]
        self.heights[col] += 1
        return row

    def place(self, col, color):
        piece = self._disc(color).move_to(self.pos(self._next_row(col), col))
        self.pieces.add(piece)
        return piece

    def drop(self, col, color, run_time=0.4):
        """Animation of a piece falling into column `col`."""
        row = self._next_row(col)
        piece = self._disc(color).move_to(self.pos(0, col) + UP * 1.3 * self.cell)
        self.pieces.add(piece)
        return piece.animate(run_time=run_time, rate_func=rate_functions.ease_in_quad).move_to(self.pos(row, col))


class Base(Slide):
    def heading(self, text):
        title = T(text, 40, weight=BOLD).to_corner(UL, buff=0.55)
        bar = Line(ORIGIN, RIGHT * 1.1, color=ACCENT, stroke_width=4).next_to(title, DOWN, buff=0.14,
                                                                              aligned_edge=LEFT)
        return VGroup(title, bar)

    def show_heading(self, text):
        heading = self.heading(text)
        self.play(FadeIn(heading, shift=RIGHT * 0.3), run_time=0.6)
        return heading

    def clear(self, run_time=0.5):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=run_time)


# ---------------------------------------------------------------------------------------
# 1. Title
# ---------------------------------------------------------------------------------------
class Title(Base):
    def construct(self):
        self.next_slide(notes=(
            "Hello everyone. My project trains Connect Four agents with the AlphaZero approach, "
            "only from self-play, and compares two network architectures of the same size: an MLP and a CNN."))
        board = Board(cell=0.5).move_to(RIGHT * 4.6 + DOWN * 0.2)
        title = VGroup(
            T("Comparing an MLP and a CNN", 40, weight=BOLD),
            T("for Connect Four", 40, weight=BOLD),
            T("using the AlphaZero approach", 32, ACCENT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        info = VGroup(
            T("Julian Albers", 24),
            T("Deep Neural Networks (ELE680)", 22, MUTED),
            T("github.com/julian-al-03/Connect-Four-RL", 20, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        left = VGroup(title, info).arrange(DOWN, aligned_edge=LEFT, buff=0.6).to_edge(LEFT, buff=0.8)

        self.play(FadeIn(board, shift=UP * 0.3))
        for col, color in zip([3, 3, 2, 2, 4, 4, 5], [P1, P2] * 4):
            self.play(board.drop(col, color))
        win = VGroup(*[Circle(radius=0.42 * board.cell, color=WHITE, stroke_width=4).move_to(board.pos(5, c))
                       for c in range(2, 6)])
        self.play(Create(win), Write(title), run_time=1.2)
        self.play(FadeIn(info, shift=UP * 0.2))


# ---------------------------------------------------------------------------------------
# 2. Task and research questions
# ---------------------------------------------------------------------------------------
class Questions(Base):
    def construct(self):
        self.next_slide(notes=(
            "Connect Four: a 6 by 7 board, so there are at most 7 legal moves per position. "
            "The game was solved in 1988, the first player wins with perfect play. "
            "Our agents only know the rules and learn everything else from games against themselves."))
        heading = self.show_heading("Task and research questions")
        board = Board(cell=0.42)
        for col, color in zip([3, 2, 3, 4, 4, 3], [P1, P2] * 3):
            board.place(col, color)
        facts = bullets([
            "6 × 7 board, at most\n7 legal moves",
            "Solved in 1988:\nthe first player wins",
            "Learned from self-play only:\nrules, but no human games",
        ], size=22)
        left = VGroup(board, facts).arrange(DOWN, buff=0.5).to_edge(LEFT, buff=0.9).shift(DOWN * 0.35)
        self.play(FadeIn(board, shift=UP * 0.2))
        self.play(LaggedStart(*[FadeIn(f, shift=RIGHT * 0.2) for f in facts], lag_ratio=0.3))

        def question(number, lines, color):
            text = VGroup(*[T(line, 24) for line in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            badge = VGroup(Circle(radius=0.32, color=color, fill_color=color, fill_opacity=1),
                           T(str(number), 28, BG, weight=BOLD))
            content = VGroup(badge, text).arrange(RIGHT, buff=0.35)
            box = panel(content.width + 0.7, content.height + 0.6, color).move_to(content)
            return VGroup(box, content)

        q1 = question(1, ["Does the CNN outperform the MLP", "when trained in the same pipeline?"], CNN_C)
        q2 = question(2, ["How much do the exploration", "and simulation settings matter?"], MLP_C)
        settings = VGroup(code("simulations", 22), code("temperature_moves", 22), code("c_puct", 22))
        settings.arrange(RIGHT, buff=0.35)
        right = VGroup(q1, q2).arrange(DOWN, buff=0.6, aligned_edge=LEFT).to_edge(RIGHT, buff=0.6).shift(DOWN * 0.3)
        settings.next_to(q2, DOWN, buff=0.3)

        self.next_slide(notes=(
            "First question: does a CNN, which knows that neighbouring cells belong together, "
            "outperform an MLP with the same number of parameters, trained in exactly the same pipeline?"))
        self.play(FadeIn(q1, shift=LEFT * 0.3))
        self.next_slide(notes=(
            "Second question: how much do the main search and exploration settings matter: "
            "the number of simulations, the temperature, and c_puct. I'll explain all three in a moment."))
        self.play(FadeIn(q2, shift=LEFT * 0.3))
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.1) for s in settings], lag_ratio=0.2))


# ---------------------------------------------------------------------------------------
# 3. The AlphaZero loop
# ---------------------------------------------------------------------------------------
class Loop(Base):
    def construct(self):
        self.next_slide(notes=(
            "AlphaZero repeats one loop. The network takes a position and returns a policy p, "
            "a probability for each of the 7 columns, and a value v, the expected outcome. "
            "With this network the agent plays games against itself, using tree search for every move. "
            "Every position becomes a training sample, which goes into a replay buffer, "
            "and the network is trained on that buffer. The improved network then plays the next games."))
        heading = self.show_heading("AlphaZero: learning from self-play")
        centre = DOWN * 0.55

        def node(title_text, detail, color):
            title = T(title_text, 26, weight=BOLD)
            content = VGroup(title, detail).arrange(DOWN, buff=0.12)
            box = panel(4.0, 1.35, color).move_to(content)
            return VGroup(box, content)

        net = node("Network", M(r"f(s) = (\mathbf{p},\, v)", 32), ACCENT).move_to(centre + UP * 2.05)
        play = node("Self-play", T("MCTS for every move", 22, MUTED), MLP_C).move_to(centre + RIGHT * 4.3)
        buffer = node("Replay buffer", M(r"(s,\, \boldsymbol{\pi},\, z)", 32), GOOD).move_to(centre + DOWN * 2.05)
        train = node("Training", T("gradient steps", 22, MUTED), CNN_C).move_to(centre + LEFT * 4.3)
        nodes = [net, play, buffer, train]
        arrows = VGroup(*[
            CurvedArrow(a.get_corner(corner_a), b.get_corner(corner_b), angle=-PI / 4, color=MUTED, stroke_width=3)
            for a, b, corner_a, corner_b in [
                (net, play, RIGHT, UP), (play, buffer, DOWN, RIGHT),
                (buffer, train, LEFT, DOWN), (train, net, UP, LEFT)]
        ])
        for n, a in zip(nodes, arrows):
            self.play(FadeIn(n, scale=0.9), run_time=0.5)
            self.play(Create(a), run_time=0.4)

        path = Ellipse(width=8.6, height=4.1).move_to(centre).reverse_points()
        token = Dot(color=ACCENT, radius=0.11).move_to(path.get_start())
        self.play(FadeIn(token))
        self.play(MoveAlongPath(token, path), run_time=3, rate_func=linear)
        self.play(FadeOut(token))

        self.next_slide(notes=(
            "Our numbers: one iteration plays 100 self-play games with 100 simulations per move. "
            "The buffer keeps the last 100,000 samples, plus mirrored copies, since the board is symmetric. "
            "Then we do 400 gradient steps with batches of 128. We repeat this for 100 iterations."))
        details = [
            (net, "MLP or CNN"),
            (play, "100 games, 100 simulations"),
            (buffer, "100,000 samples + mirrored"),
            (train, "400 steps × batch 128"),
        ]
        changes = []
        for n, text in details:
            new = T(text, 19, ACCENT).move_to(n[1][1])
            changes.append(FadeTransform(n[1][1], new))
        repeat = T("× 100 iterations", 30, ACCENT, weight=BOLD).move_to(centre)
        self.play(LaggedStart(*changes, lag_ratio=0.25))
        self.play(Write(repeat))


# ---------------------------------------------------------------------------------------
# 4. Monte Carlo tree search
# ---------------------------------------------------------------------------------------
class Search(Base):
    def construct(self):
        self.next_slide(notes=(
            "The search builds a tree of positions. One simulation walks down from the root, "
            "always choosing the move with the highest PUCT score: Q is how good the move looked so far, "
            "and the second term prefers moves with a high prior from the network that were rarely visited. "
            "c_puct sets the balance between the two."))
        heading = self.show_heading("Monte Carlo tree search")

        def tree_node(point, count):
            circle = Circle(radius=0.3, color=FG, stroke_width=2, fill_color=PANEL, fill_opacity=1).move_to(point)
            label = T(str(count), 18).move_to(circle)
            return VGroup(circle, label)

        pts = {
            "root": [-3.8, 1.75, 0],
            "a": [-5.6, 0.35, 0], "b": [-3.8, 0.35, 0], "c": [-2.0, 0.35, 0],
            "b1": [-4.6, -1.05, 0], "b2": [-3.0, -1.05, 0],
            "leaf": [-3.0, -2.45, 0],
        }
        counts = {"root": 20, "a": 3, "b": 12, "c": 4, "b1": 4, "b2": 7}
        nodes = {k: tree_node(pts[k], counts[k]) for k in counts}
        edges = {(p, c): Line(pts[p], pts[c], color=MUTED, stroke_width=2)
                 for p, c in [("root", "a"), ("root", "b"), ("root", "c"), ("b", "b1"), ("b", "b2")]}
        for e in edges.values():
            e.set_z_index(-1)
        self.play(*[Create(e) for e in edges.values()], *[FadeIn(n) for n in nodes.values()])

        steps = VGroup(
            T("1  Select: highest PUCT score", 26),
            T("2  Expand: network evaluates the leaf", 26),
            T("3  Back up: value along the path", 26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(RIGHT * 2.9 + UP * 1.3)
        puct = M(r"Q(s,a) + c_{\mathrm{puct}}\, P(s,a)\, \frac{\sqrt{N(s)}}{1 + N(s,a)}", 36)
        puct.next_to(steps, DOWN, buff=0.55)

        path = [("root", "b"), ("b", "b2")]
        self.play(FadeIn(steps[0], shift=RIGHT * 0.2), Write(puct))
        for edge in path:
            self.play(edges[edge].animate.set_color(ACCENT).set_stroke(width=5),
                      nodes[edge[1]][0].animate.set_stroke(ACCENT, width=4), run_time=0.6)

        self.next_slide(notes=(
            "At a new position the network gives the prior probabilities p for the children and a value v. "
            "No random rollouts are needed."))
        leaf_edge = Line(pts["b2"], pts["leaf"], color=ACCENT, stroke_width=5).set_z_index(-1)
        leaf = tree_node(pts["leaf"], 1)
        leaf[0].set_stroke(ACCENT, width=4)
        pv = M(r"\mathbf{p},\, v", 30, ACCENT).next_to(leaf, RIGHT, buff=0.25)
        self.play(FadeIn(steps[1], shift=RIGHT * 0.2), Create(leaf_edge), FadeIn(leaf))
        self.play(Write(pv))

        self.next_slide(notes=(
            "The value is passed back up the path. The sign flips at every level, "
            "because a good position for one player is a bad one for the other. "
            "The visit counts along the path increase by one."))
        self.play(FadeIn(steps[2], shift=RIGHT * 0.2))
        chain = ["leaf", "b2", "b", "root"]
        signs = [r"+v", r"-v", r"+v", r"-v"]
        all_nodes = {**nodes, "leaf": leaf}
        for name, sign in zip(chain, signs):
            tag = M(sign, 28, ACCENT).next_to(all_nodes[name], LEFT, buff=0.15)
            anims = [FadeIn(tag, shift=UP * 0.2)]
            if name in counts:
                counts[name] += 1
                new_label = T(str(counts[name]), 18).move_to(all_nodes[name][0])
                anims.append(Transform(all_nodes[name][1], new_label))
            self.play(*anims, run_time=0.45)
            self.play(FadeOut(tag), run_time=0.25)

        self.next_slide(notes=(
            "After all simulations, the visit counts of the root's children, normalised, "
            "give the search distribution pi. It is usually better than the raw network output, "
            "so it becomes the training target for the policy. Then a move is played and the search starts again."))
        self.play(FadeOut(steps), FadeOut(puct), FadeOut(pv))
        pi_formula = M(r"\pi_a = \frac{N(s,a)}{\sum_b N(s,b)}", 40).move_to(RIGHT * 2.9 + UP * 1.4)
        visits = [counts["a"], counts["b"], counts["c"]]
        total = sum(visits)
        bars = VGroup()
        for i, (v, color) in enumerate(zip(visits, [MUTED, ACCENT, MUTED])):
            bar = Rectangle(width=0.8, height=3.0 * v / total, stroke_width=0, fill_color=color, fill_opacity=1)
            bar.move_to(RIGHT * (1.7 + 1.2 * i) + DOWN * 1.9, aligned_edge=DOWN)
            label = T(f"{v / total:.2f}", 20).next_to(bar, UP, buff=0.1)
            bars.add(VGroup(bar, label))
        axis = Line(RIGHT * 1.0 + DOWN * 1.9, RIGHT * 4.8 + DOWN * 1.9, color=MUTED)
        names = VGroup(*[T(n, 20, MUTED).next_to(b[0], DOWN, buff=0.15) for n, b in zip("abc", bars)])
        self.play(Write(pi_formula))
        self.play(Create(axis), *[GrowFromEdge(b[0], DOWN) for b in bars], FadeIn(names))
        self.play(*[FadeIn(b[1]) for b in bars])


# ---------------------------------------------------------------------------------------
# 5. Three ways to explore
# ---------------------------------------------------------------------------------------
class Exploration(Base):
    def construct(self):
        self.next_slide(notes=(
            "There are three places where the agent explores. c_puct works inside the tree. "
            "Dirichlet noise is added to the priors at the root, so the search also looks at moves the network dislikes. "
            "And temperature_moves decides how the actual move is chosen: for the first k moves of a game it is "
            "sampled from pi, afterwards the most visited move is played. We swept c_puct and the temperature."))
        heading = self.show_heading("Three ways to explore")

        def card(name, where, formula, note, swept):
            title = code(name, 25)
            where_text = T(where, 22, MUTED)
            body = VGroup(title, where_text, formula, T(note, 21), T(swept, 21, ACCENT))
            body.arrange(DOWN, buff=0.32)
            box = panel(4.1, 4.4).move_to(body)
            return VGroup(box, body)

        cards = VGroup(
            card("c_puct", "inside the tree", M(r"c_{\mathrm{puct}}\, P \frac{\sqrt{N}}{1 + n}", 34),
                 "weight of prior and\nrarely visited moves", "swept: 0.5 · 1.5 · 4"),
            card("Dirichlet noise", "priors at the root",
                 VGroup(M(r"P' = (1-\varepsilon) P + \varepsilon\, \eta", 34),
                        M(r"\eta \sim \mathrm{Dir}(\alpha),\; \alpha = 1,\; \varepsilon = 0.25", 26)
                        ).arrange(DOWN, buff=0.2),
                 "self-play only", "fixed"),
            card("temperature_moves", "the move that is played",
                 M(r"a \sim \boldsymbol{\pi} \;\;\text{for the first } k \text{ moves}", 30),
                 "then the most visited move", "swept: 0 · 5 · 10 · 20"),
        ).arrange(RIGHT, buff=0.35).shift(DOWN * 0.45)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.3) for c in cards], lag_ratio=0.35), run_time=2)


# ---------------------------------------------------------------------------------------
# 6. Training the network
# ---------------------------------------------------------------------------------------
class Training(Base):
    def construct(self):
        self.next_slide(notes=(
            "Every position of a self-play game becomes a sample: the position s, the search distribution pi, "
            "and the final result z, seen from the player to move. The loss is the AlphaZero loss: "
            "a squared error for the value and a cross-entropy between pi and the network's policy. "
            "L2 regularisation comes from Adam's weight decay."))
        heading = self.show_heading("Training the network")
        board = Board(cell=0.42)
        for col, color in zip([3, 3, 2, 4, 2, 2], [P1, P2] * 3):
            board.place(col, color)
        probs = [0.02, 0.18, 0.05, 0.10, 0.55, 0.08, 0.02]
        bars = VGroup(*[
            Rectangle(width=0.3, height=0.05 + 2.0 * p, stroke_width=0, fill_color=ACCENT, fill_opacity=1)
            for p in probs])
        board.move_to(LEFT * 3.6 + UP * 0.75)
        baseline_y = board.get_bottom()[1] - 1.75
        for col, bar in enumerate(bars):
            bar.move_to([board.pos(5, col)[0], baseline_y, 0], aligned_edge=DOWN)
        pi_label = M(r"\boldsymbol{\pi}", 34, ACCENT).next_to(bars, LEFT, buff=0.35)
        z_label = M(r"z = +1", 34).next_to(bars, DOWN, buff=0.4)
        s_label = M(r"s", 34).next_to(board, LEFT, buff=0.35)
        self.play(FadeIn(board), FadeIn(s_label))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.08), FadeIn(pi_label))
        self.play(FadeIn(z_label, shift=UP * 0.2))

        loss = MathTex(r"L", r"=", r"(z - v)^2", r"-", r"\boldsymbol{\pi}^\top \log \mathbf{p}", font_size=46)
        loss.move_to(RIGHT * 2.9 + UP * 1.2)
        value_brace = Brace(loss[2], DOWN, color=MUTED)
        policy_brace = Brace(loss[4], DOWN, color=MUTED)
        value_text = T("value head", 22, MUTED).next_to(value_brace, DOWN, buff=0.1)
        policy_text = T("policy head", 22, MUTED).next_to(policy_brace, DOWN, buff=0.1)
        optim = T("Adam, lr 0.001, weight decay 0.0001", 22, MUTED).next_to(loss, DOWN, buff=1.5)
        self.play(Write(loss))
        self.play(GrowFromCenter(value_brace), FadeIn(value_text), GrowFromCenter(policy_brace), FadeIn(policy_text))
        self.play(FadeIn(optim))

        self.next_slide(notes=(
            "Connect Four is left-right symmetric, so every sample can be mirrored: "
            "flip the board and pi, keep z. This doubles the training data for free."))
        mirrored = VGroup(board.copy(), bars.copy())
        self.play(FadeOut(VGroup(loss, value_brace, policy_brace, value_text, policy_text, optim)))
        self.play(mirrored.animate.move_to(RIGHT * 2.9 + mirrored.get_center()[1] * UP), run_time=0.8)
        self.play(mirrored.animate.flip(UP), run_time=1.0)
        mirror_label = T("mirrored copy, same z", 24, ACCENT).next_to(mirrored, DOWN, buff=0.5)
        arrow = Arrow(board.get_right() + RIGHT * 0.2, [mirrored[0].get_left()[0] - 0.2, board.get_y(), 0],
                      color=MUTED, buff=0.1)
        self.play(GrowArrow(arrow), FadeIn(mirror_label))


# ---------------------------------------------------------------------------------------
# 7. The two networks
# ---------------------------------------------------------------------------------------
class Networks(Base):
    def construct(self):
        self.next_slide(notes=(
            "Both networks get the board as two 6 by 7 planes, own pieces and opponent pieces, "
            "and both have about 171 thousand parameters, so a difference is not just about size. "
            "The MLP flattens the board into 84 numbers and uses three layers of 256 units."))
        heading = self.show_heading("Two networks, ~171k parameters each")

        def layer(label, height, color, width=0.55):
            box = RoundedRectangle(width=width, height=height, corner_radius=0.08, stroke_color=color,
                                   stroke_width=2, fill_color=color, fill_opacity=0.25)
            return VGroup(box, T(label, 18).move_to(box).rotate(PI / 2))

        def heads(color):
            p = VGroup(RoundedRectangle(width=1.0, height=0.5, corner_radius=0.08, stroke_color=color,
                                        fill_color=color, fill_opacity=0.25), M(r"\mathbf{p}\;(7)", 24))
            v = VGroup(RoundedRectangle(width=1.0, height=0.5, corner_radius=0.08, stroke_color=color,
                                        fill_color=color, fill_opacity=0.25), M(r"v\;(1)", 24))
            for g in (p, v):
                g[1].move_to(g[0])
            return VGroup(p, v).arrange(DOWN, buff=0.25)

        def row(name, color, board, blocks, params):
            label = T(name, 30, color, weight=BOLD)
            chain = VGroup(board, *blocks, heads(color)).arrange(RIGHT, buff=0.45)
            arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.06, color=MUTED, stroke_width=2,
                                    max_tip_length_to_length_ratio=0.35)
                              for a, b in zip(chain[:-1], chain[1:])])
            params_text = T(params, 22, color)
            group = VGroup(label, VGroup(chain, arrows), params_text).arrange(RIGHT, buff=0.5)
            return group, chain, arrows

        mlp_board = Board(cell=0.24)
        cnn_board = Board(cell=0.24)
        for b in (mlp_board, cnn_board):
            for col, color in zip([3, 2, 3, 4, 4], [P1, P2] * 3):
                b.place(col, color)
        flat = VGroup(*[Dot(radius=0.035, color=MLP_C) for _ in range(14)]).arrange(DOWN, buff=0.07)
        flat_label = T("84", 18, MUTED).next_to(flat, DOWN, buff=0.08)
        mlp_blocks = [VGroup(flat, flat_label)] + [layer("256", 1.6, MLP_C) for _ in range(3)]
        cnn_blocks = [layer("3×3 conv, 48", 1.6, CNN_C, 0.7)] + [layer("res block", 1.4, CNN_C) for _ in range(4)]
        mlp_row, mlp_chain, mlp_arrows = row("MLP", MLP_C, mlp_board, mlp_blocks, "171,656")
        cnn_row, cnn_chain, cnn_arrows = row("CNN", CNN_C, cnn_board, cnn_blocks, "171,178")
        rows = VGroup(mlp_row, cnn_row).arrange(DOWN, buff=0.7, aligned_edge=LEFT).shift(DOWN * 0.5)
        rows.set_x(0)

        self.play(FadeIn(mlp_row[0]), FadeIn(mlp_board))
        self.play(LaggedStart(*[FadeIn(m) for m in list(mlp_chain[1:]) + list(mlp_arrows)], lag_ratio=0.1),
                  FadeIn(mlp_row[2]))

        self.next_slide(notes=(
            "The CNN is a small version of the AlphaGo Zero residual network: a 3 by 3 convolution with 48 channels, "
            "four residual blocks with batch normalisation and skip connections, and the same two heads."))
        self.play(FadeIn(cnn_row[0]), FadeIn(cnn_board))
        self.play(LaggedStart(*[FadeIn(m) for m in list(cnn_chain[1:]) + list(cnn_arrows)], lag_ratio=0.1),
                  FadeIn(cnn_row[2]))

        self.next_slide(notes=(
            "The key difference: a convolution uses the same 3 by 3 filter at every position of the board. "
            "A pattern like three in a row is learned once and recognised everywhere. "
            "The MLP has no notion of neighbouring cells and must learn each pattern separately at every position."))
        kernel = Square(side_length=3 * cnn_board.cell, color=ACCENT, stroke_width=4)
        kernel.move_to(cnn_board.pos(1, 1))
        self.play(Create(kernel))
        for r, c in [(1, 3), (1, 5), (3, 5), (3, 3), (4, 3), (3, 1)]:
            self.play(kernel.animate.move_to(cnn_board.pos(r, c)), run_time=0.45)
        shared = T("same filter at every position", 22, ACCENT).next_to(cnn_board, UP, buff=0.12)
        self.play(FadeIn(shared, shift=UP * 0.1))


# ---------------------------------------------------------------------------------------
# 8. Experiments
# ---------------------------------------------------------------------------------------
class Setup(Base):
    def construct(self):
        self.next_slide(notes=(
            "All runs use the same settings unless stated otherwise, and every configuration is trained with three seeds. "
            "Everything ran on a CPU machine with 48 threads; one MLP run took about 1.2 hours, one CNN run about 4 hours."))
        heading = self.show_heading("Experiments")
        settings = [
            ("iterations", "100"), ("games per iteration", "100"), ("simulations per move", "100"),
            ("gradient steps", "400 × batch 128"), ("replay buffer", "100,000 samples"),
            ("seeds", "3 per configuration"), ("hardware", "CPU, 48 threads"),
        ]
        keys = VGroup(*[T(k, 22, MUTED) for k, _ in settings]).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        values = VGroup(*[T(v, 22) for _, v in settings])
        for key, value in zip(keys, values):
            value.next_to(key, RIGHT, buff=0.4).align_to(keys, RIGHT).shift(RIGHT * 2.3)
            value.match_y(key)
        grid = VGroup(keys, values)
        box = panel(grid.width + 0.8, grid.height + 1.3).move_to(grid).shift(UP * 0.25)
        box_title = T("Training setup", 26, weight=BOLD).next_to(box.get_top(), DOWN, buff=0.25)
        grid.next_to(box_title, DOWN, buff=0.3)
        left = VGroup(box, box_title, grid).to_edge(LEFT, buff=0.6).shift(DOWN * 0.45)
        self.play(FadeIn(box), FadeIn(box_title))
        self.play(LaggedStart(*[FadeIn(VGroup(k, v), shift=RIGHT * 0.1) for k, v in zip(keys, values)],
                              lag_ratio=0.12))

        def experiment(number, title, detail, color):
            badge = VGroup(Circle(radius=0.27, color=color, fill_color=color, fill_opacity=1),
                           T(str(number), 24, BG, weight=BOLD))
            text = VGroup(T(title, 26, weight=BOLD), detail).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            return VGroup(badge, text).arrange(RIGHT, buff=0.3, aligned_edge=UP)

        exps = VGroup(
            experiment(1, "MLP vs CNN", T("same pipeline, same settings", 22, MUTED), CNN_C),
            experiment(2, "Hyperparameter sweeps",
                       VGroup(code("temperature_moves · c_puct · simulations", 16),
                              T("one at a time, for both networks", 22, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1),
                       MLP_C),
            experiment(3, "Training only on new games", T("MLP, 500 games, buffer emptied", 22, MUTED), GOOD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.55).next_to(left, RIGHT, buff=0.6).shift(UP * 0.1)
        for i, e in enumerate(exps):
            if i:
                self.next_slide(notes=[
                    "",
                    "Second, sweeps of the three settings from the second question, changing one at a time, for both networks.",
                    "Third, a follow-up experiment that I'll come back to at the end: training only on new games.",
                ][i])
            else:
                self.next_slide(notes="Three experiments. First, the direct comparison of MLP and CNN.")
            self.play(FadeIn(e, shift=LEFT * 0.2))


# ---------------------------------------------------------------------------------------
# 9. Evaluation
# ---------------------------------------------------------------------------------------
class Evaluation(Base):
    def construct(self):
        self.next_slide(notes=(
            "For evaluation, the agents search with 100 simulations and play the most visited move, "
            "without noise or temperature. We also test the raw network: just the move with the highest prior, no search. "
            "The opponents are fixed and do not learn: random, greedy, which takes immediate wins and blocks, "
            "and pure MCTS with random rollouts and 100 or 400 simulations."))
        heading = self.show_heading("Evaluation")
        labels = ["random", "greedy", "pure MCTS 100", "pure MCTS 400"]
        steps = VGroup()
        for i, label in enumerate(labels):
            block = Rectangle(width=2.6, height=0.55 + 0.55 * i, stroke_width=0, fill_color=MUTED,
                              fill_opacity=0.25 + 0.15 * i)
            steps.add(VGroup(block, T(label, 20).next_to(block, DOWN, buff=0.15)))
        steps.arrange(RIGHT, buff=0.25, aligned_edge=DOWN)
        for s in steps:
            s[1].next_to(s[0], DOWN, buff=0.15)
        top_y = steps[3][0].get_top()[1] + 0.35
        stronger = Arrow([steps[0][0].get_x(), top_y, 0], [steps[3][0].get_x(), top_y, 0], color=ACCENT, buff=0)
        stronger_text = T("stronger opponents", 20, ACCENT).next_to(stronger, UP, buff=0.1)
        ladder = VGroup(steps, stronger, stronger_text).move_to(UP * 0.6)
        agent = VGroup(
            T("Our agents:", 24, weight=BOLD),
            T("network + MCTS (100 simulations, no noise, most visited move)", 22),
            T("or the raw network (highest prior, no search)", 22, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(ladder, DOWN, buff=0.5)
        self.play(LaggedStart(*[GrowFromEdge(s[0], DOWN) for s in steps], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(s[1]) for s in steps], lag_ratio=0.15))
        self.play(GrowArrow(stronger), FadeIn(stronger_text))
        self.play(FadeIn(agent, shift=UP * 0.2))

        self.next_slide(notes=(
            "A search agent is deterministic, so two of them would always replay the same game. "
            "So every game starts with four random moves, and every opening is played with both colours. "
            "The score counts a win as 1 and a draw as one half; 0.5 means equally strong. "
            "We play 200 games per pairing and report the mean over the three seeds, with the lowest and highest seed."))
        self.play(FadeOut(ladder), FadeOut(agent))
        board = Board(cell=0.38)
        for col, color in zip([1, 5, 5, 0], [P1, P2] * 2):
            board.place(col, color)
        swap = board.copy()  # the same opening with the colours swapped
        for piece, color in zip(swap.pieces, [P2, P1, P2, P1]):
            piece.set_fill(color)
        pair = VGroup(board, swap).arrange(RIGHT, buff=0.6).move_to(LEFT * 3.3 + UP * 0.4)
        caption = T("4 random opening moves,\nplayed with both colours", 22, MUTED).next_to(pair, DOWN, buff=0.35)
        score = M(r"S = \frac{W + D/2}{N}", 50).move_to(RIGHT * 3.3 + UP * 0.9)
        score_notes = VGroup(
            T("0.5 = equally strong", 24, ACCENT),
            T("N = 200 games per pairing", 22, MUTED),
            T("mean over 3 seeds (lowest – highest)", 22, MUTED),
        ).arrange(DOWN, buff=0.18).next_to(score, DOWN, buff=0.45)
        self.play(FadeIn(pair[0]))
        self.play(TransformFromCopy(pair[0], pair[1]))
        self.play(FadeIn(caption))
        self.play(Write(score))
        self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.1) for n in score_notes], lag_ratio=0.25))


# ---------------------------------------------------------------------------------------
# 10. Result: CNN against MLP
# ---------------------------------------------------------------------------------------
class HeadToHead(Base):
    def construct(self):
        self.next_slide(notes=(
            "The first answer. Playing directly against the MLP, the CNN scores 0.655 with search, "
            "and 0.708 when both play without search. It won all nine pairings of the three seeds each. "
            "The gap is larger without search, so the search covers up part of the MLP's weaknesses."))
        heading = self.show_heading("Result 1: the CNN beats the MLP")
        subtitle = T("Score of the CNN against the MLP (3 × 3 seed pairings, 200 games each)", 22, MUTED)
        subtitle.next_to(heading, DOWN, buff=0.35, aligned_edge=LEFT)
        x0, length, y_top = -3.0, 8.0, 0.9

        def x_of(s):
            return x0 + length * s

        axis = NumberLine(x_range=[0, 1, 0.25], length=length, include_numbers=True, font_size=22,
                          color=MUTED).move_to([x0 + length / 2, y_top - 2.6, 0])
        even = DashedLine([x_of(0.5), y_top + 0.6, 0], [x_of(0.5), axis.get_y(), 0], color=FG, stroke_width=2)
        even_text = T("even", 18, FG).next_to(even, UP, buff=0.08)
        rows = [("with search", 0.655, 0.590, 0.715), ("raw networks", 0.708, 0.640, 0.750)]
        self.play(FadeIn(subtitle), Create(axis), Create(even), FadeIn(even_text))
        for i, (name, mean, low, high) in enumerate(rows):
            y = y_top - 1.1 * i
            bar = Rectangle(width=length * mean, height=0.55, stroke_width=0, fill_color=CNN_C, fill_opacity=0.85)
            bar.move_to([x0, y, 0], aligned_edge=LEFT)
            whisker = VGroup(Line([x_of(low), y, 0], [x_of(high), y, 0], color=FG, stroke_width=3),
                             *[Line([x_of(v), y - 0.15, 0], [x_of(v), y + 0.15, 0], color=FG, stroke_width=3)
                               for v in (low, high)])
            label = T(name, 24).next_to([x0, y, 0], LEFT, buff=0.3)
            value = T(f"{mean:.3f}", 24, weight=BOLD).next_to(whisker, RIGHT, buff=0.2)
            if i:
                self.next_slide(notes=(
                    "Without search the difference is even larger: the raw MLP is only about as strong as "
                    "the greedy agent, while the raw CNN clearly beats it."))
            self.play(FadeIn(label), GrowFromEdge(bar, LEFT))
            self.play(Create(whisker), FadeIn(value))

        self.next_slide(notes=(
            "The price: the CNN trains about 3.5 times slower on our CPU, because every convolution weight is applied "
            "at all 42 positions. But in the training curves, the CNN reaches the MLP's final level after about "
            "20 to 30 iterations, which takes roughly as long as the whole MLP run."))
        cost_title = T("Training time per run (100 iterations, shared CPU machine)", 22, MUTED)
        cost_title.move_to([0, -2.55, 0])
        cost = VGroup()
        for i, (name, hours, color) in enumerate([("MLP", 1.16, MLP_C), ("CNN", 4.0, CNN_C)]):
            y = -3.05 - 0.45 * i
            bar = Rectangle(width=1.6 * hours, height=0.32, stroke_width=0, fill_color=color, fill_opacity=0.85)
            bar.move_to([x0, y, 0], aligned_edge=LEFT)
            cost.add(VGroup(T(name, 20, color).next_to([x0, y, 0], LEFT, buff=0.3), bar,
                            T(f"{hours:.2f} h" if hours < 2 else "4 h", 20).next_to(bar, RIGHT, buff=0.15)))
        self.play(FadeIn(cost_title), *[GrowFromEdge(c[1], LEFT) for c in cost], *[FadeIn(c[0]) for c in cost])
        self.play(*[FadeIn(c[2]) for c in cost])


# ---------------------------------------------------------------------------------------
# 11. Result: against the baselines
# ---------------------------------------------------------------------------------------
class Baselines(Base):
    def construct(self):
        self.next_slide(notes=(
            "Against the fixed opponents, the CNN scores higher everywhere. With search, both beat random and greedy "
            "almost always. Against pure MCTS with 400 simulations, the MLP is roughly even, the CNN reaches 0.7."))
        heading = self.show_heading("Result 2: against fixed opponents")
        opponents = ["random", "greedy", "pure MCTS 100", "pure MCTS 400"]
        search = {"MLP": [0.997, 0.929, 0.753, 0.522], "CNN": [0.999, 0.966, 0.851, 0.700]}
        raw = {"MLP": [0.884, 0.498, 0.277, 0.168], "CNN": [0.983, 0.861, 0.630, 0.448]}
        base_y, height = -2.7, 4.3
        xs = [-4.8, -1.6, 1.6, 4.8]

        def y_of(s):
            return base_y + height * s

        axis = Line([-6.4, base_y, 0], [6.4, base_y, 0], color=MUTED)
        even = DashedLine([-6.4, y_of(0.5), 0], [6.4, y_of(0.5), 0], color=MUTED, stroke_width=1.5)
        even_text = T("0.5", 18, MUTED).next_to(even, LEFT, buff=0.1)
        names = VGroup(*[T(o, 22).move_to([x, base_y - 0.35, 0]) for o, x in zip(opponents, xs)])

        def bars(values):
            group = VGroup()
            for net, color, dx in [("MLP", MLP_C, -0.45), ("CNN", CNN_C, 0.45)]:
                for x, v in zip(xs, values[net]):
                    bar = Rectangle(width=0.8, height=height * v, stroke_width=0, fill_color=color, fill_opacity=0.9)
                    bar.move_to([x + dx, base_y, 0], aligned_edge=DOWN)
                    label = T(f"{v:.2f}", 18).next_to(bar, UP, buff=0.08)
                    group.add(VGroup(bar, label))
            return group

        legend = VGroup(*[VGroup(Square(0.25, stroke_width=0, fill_color=c, fill_opacity=1), T(n, 22))
                          .arrange(RIGHT, buff=0.15) for n, c in [("MLP", MLP_C), ("CNN", CNN_C)]])
        legend.arrange(RIGHT, buff=0.5).to_corner(UR, buff=0.6)
        mode = T("network + search", 26, ACCENT).next_to(legend, DOWN, buff=0.25).align_to(legend, RIGHT)
        search_bars = bars(search)
        self.play(Create(axis), FadeIn(names), Create(even), FadeIn(even_text), FadeIn(legend), FadeIn(mode))
        self.play(LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in search_bars], lag_ratio=0.05))
        self.play(*[FadeIn(b[1]) for b in search_bars])

        self.next_slide(notes=(
            "Without search, the scores drop a lot, especially for the MLP: it is only even with the greedy agent "
            "and loses clearly to pure MCTS. The raw CNN is still close to even against pure MCTS with 400 simulations."))
        ghosts = VGroup(*[b[0].copy().set_fill(opacity=0).set_stroke(MUTED, 1.5) for b in search_bars])
        raw_bars = bars(raw)
        new_mode = T("raw network (no search)", 26, ACCENT).move_to(mode, aligned_edge=RIGHT)
        self.add(ghosts)
        self.play(*[Transform(a, b) for a, b in zip(search_bars, raw_bars)], Transform(mode, new_mode), run_time=1.5)


# ---------------------------------------------------------------------------------------
# 12. Result: hyperparameter sweeps
# ---------------------------------------------------------------------------------------
SWEEPS = [  # (name, values, main value, MLP (mean, low, high), CNN (mean, low, high)); score vs pure MCTS 100
    ("temperature_moves", ["0", "5", "10", "20"], "10",
     [(0.508, 0.470, 0.530), (0.650, 0.593, 0.690), (0.753, 0.695, 0.818), (0.725, 0.710, 0.745)],
     [(0.736, 0.728, 0.743), (0.827, 0.805, 0.870), (0.851, 0.802, 0.885), (0.853, 0.825, 0.882)]),
    ("c_puct", ["0.5", "1.5", "4"], "1.5",
     [(0.633, 0.588, 0.680), (0.753, 0.695, 0.818), (0.730, 0.700, 0.755)],
     [(0.759, 0.723, 0.780), (0.851, 0.802, 0.885), (0.823, 0.767, 0.875)]),
    ("simulations", ["25", "50", "100", "200"], "100",
     [(0.690, 0.675, 0.718), (0.742, 0.698, 0.767), (0.753, 0.695, 0.818), (0.714, 0.690, 0.738)],
     [(0.825, 0.797, 0.863), (0.829, 0.797, 0.848), (0.851, 0.802, 0.885), (0.848, 0.818, 0.865)]),
]
SWEEP_NOTES = [
    "Results against pure MCTS 100, mean and seed range. Temperature first: without sampled moves, temperature 0, "
    "the MLP drops from 0.75 to 0.51, the CNN from 0.85 to 0.74. Temperature 5 is also weaker; 10 and 20 are tied.",
    "c_puct: the small value, 0.5, is clearly worse for both networks, by about 0.1. A larger value, 4, does not hurt.",
    "The number of simulations during training changes the score by at most about 0.06, and most seed ranges overlap. "
    "Only the MLP with 25 simulations is clearly weaker against pure MCTS 400, not shown here.",
]
SWEEP_TAKEAWAYS = ["temperature 0: −0.25 (MLP), −0.12 (CNN)", "c_puct 0.5: about −0.1 for both",
                   "at most ±0.06, ranges overlap"]


class Sweeps(Base):
    def construct(self):
        heading_done = False
        x_left, width, base_y, height = -5.2, 9.4, -2.6, 4.2
        lo, hi = 0.45, 0.92

        def y_of(s):
            return base_y + height * (s - lo) / (hi - lo)

        current = None
        for i, (name, values, main, mlp, cnn) in enumerate(SWEEPS):
            self.next_slide(notes=SWEEP_NOTES[i])
            if not heading_done:
                self.show_heading("Result 3: hyperparameter sweeps")
                axis = VGroup(Line([x_left, base_y, 0], [x_left, base_y + height, 0], color=MUTED))
                for tick in [0.5, 0.6, 0.7, 0.8, 0.9]:
                    axis.add(Line([x_left - 0.08, y_of(tick), 0], [x_left, y_of(tick), 0], color=MUTED),
                             T(f"{tick:.1f}", 18, MUTED).next_to([x_left - 0.1, y_of(tick), 0], LEFT, buff=0.1))
                    axis.add(DashedLine([x_left, y_of(tick), 0], [x_left + width, y_of(tick), 0], color=MUTED,
                                        stroke_width=0.8, stroke_opacity=0.4))
                ylabel = T("score vs pure MCTS 100", 20, MUTED).rotate(PI / 2).next_to(axis, LEFT, buff=0.55)
                legend = VGroup(*[VGroup(Dot(color=c), T(n, 22)).arrange(RIGHT, buff=0.15)
                                  for n, c in [("MLP", MLP_C), ("CNN", CNN_C)]]).arrange(RIGHT, buff=0.5)
                legend.to_corner(UR, buff=0.6)
                self.play(Create(axis), FadeIn(ylabel), FadeIn(legend))
                heading_done = True

            n = len(values)
            xs = [x_left + width * (k + 0.5) / n for k in range(n)]
            series = VGroup()
            for data, color, dx in [(mlp, MLP_C, -0.18), (cnn, CNN_C, 0.18)]:
                marks = VGroup(*[range_dot(x + dx, m, l, h, y_of, color) for x, (m, l, h) in zip(xs, data)])
                links = VGroup(*[Line([xs[k] + dx, y_of(data[k][0]), 0], [xs[k + 1] + dx, y_of(data[k + 1][0]), 0],
                                      color=color, stroke_width=2, stroke_opacity=0.6) for k in range(n - 1)])
                series.add(VGroup(links, marks))
            labels = VGroup(*[T(v, 24, ACCENT if v == main else FG, weight=BOLD if v == main else NORMAL)
                              .move_to([x, base_y - 0.35, 0]) for x, v in zip(xs, values)])
            main_tag = T("main runs", 18, ACCENT).next_to(labels[values.index(main)], DOWN, buff=0.08)
            title = code(name, 28).move_to([x_left, base_y + height + 0.8, 0], aligned_edge=LEFT)
            takeaway = T(SWEEP_TAKEAWAYS[i], 22, ACCENT).next_to(title, DOWN, buff=0.12, aligned_edge=LEFT)
            chart = VGroup(series, labels, main_tag, title, takeaway)
            if current is None:
                self.play(FadeIn(title), FadeIn(labels), FadeIn(main_tag))
                self.play(LaggedStart(*[Create(s) for s in series], lag_ratio=0.3), run_time=1.5)
                self.play(FadeIn(takeaway, shift=LEFT * 0.2))
            else:
                self.play(FadeOut(current), run_time=0.4)
                self.play(FadeIn(title), FadeIn(labels), FadeIn(main_tag))
                self.play(LaggedStart(*[Create(s) for s in series], lag_ratio=0.3), run_time=1.5)
                self.play(FadeIn(takeaway, shift=LEFT * 0.2))
            current = chart


# ---------------------------------------------------------------------------------------
# 13. Interpretation of the sweeps
# ---------------------------------------------------------------------------------------
class Interpretation(Base):
    def construct(self):
        self.next_slide(notes=(
            "So exploration matters much more than the amount of search. Our explanation is the variety of the "
            "training data: without sampled moves, self-play produces many similar games, so the buffer covers "
            "only a narrow set of positions. This is a hypothesis; we did not measure game variety."))
        heading = self.show_heading("Exploration matters more than search")
        rng = np.random.default_rng(3)

        def fan(spread, color):
            """Paths of 14 games from the same start; `spread` sets how much they branch."""
            paths = VGroup()
            for _ in range(14):
                points = [np.array([0.0, 0.0, 0])]
                slope = 0.0
                for _step in range(5):
                    slope = float(np.clip(slope + rng.normal(0, spread), -0.6, 0.6))
                    points.append(points[-1] + np.array([0.6, 0.6 * slope, 0]))
                paths.add(VMobject(stroke_color=color, stroke_width=2, stroke_opacity=0.8).set_points_smoothly(points))
            paths.stretch_to_fit_width(3.4)
            if paths.height > 1.6:
                paths.stretch_to_fit_height(1.6)
            return paths

        narrow = fan(0.02, MUTED)
        wide = fan(0.25, ACCENT)
        narrow_group = VGroup(narrow, T("little exploration", 22, MUTED).next_to(narrow, DOWN, buff=0.3))
        wide_group = VGroup(wide, T("more exploration", 22, ACCENT).next_to(wide, DOWN, buff=0.3))
        fans = VGroup(narrow_group, wide_group).arrange(DOWN, buff=0.9).to_edge(LEFT, buff=0.9).shift(DOWN * 1.0)
        caption = T("self-play games from the same start", 20, MUTED).next_to(fans, UP, buff=0.35)
        self.play(FadeIn(caption))
        self.play(*[Create(p) for p in narrow], run_time=1.2)
        self.play(FadeIn(narrow_group[1]))
        self.play(*[Create(p) for p in wide], run_time=1.2)
        self.play(FadeIn(wide_group[1]))

        points = bullets([
            "Less exploration → similar games →\nnarrow replay buffer",
            "MLP suffers more: without weight sharing\nit needs more varied positions",
            "Evaluation starts from random openings,\nwhich may favour varied training",
        ], size=22, buff=0.35).next_to(fans, RIGHT, buff=1.1).align_to(caption, UP)
        self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in points], lag_ratio=0.4))

        self.next_slide(notes=(
            "Why don't more simulations help, although AlphaZero relies on search? With at most 7 legal moves, "
            "even 25 simulations can visit every root move several times. And the small drop at 200 may be noise; "
            "if it is real, a possible reason is that more simulations concentrate pi on fewer moves, "
            "so sampling from it gives less varied games, similar to a lower temperature."))
        sims = bullets([
            "More simulations: no gain. At most 7 moves,\nso even 25 simulations can cover the root",
            "Possible reason for the small drop at 200:\nsharper targets → less varied games (hypothesis)",
        ], size=22, buff=0.35, dot_color=MLP_C).next_to(points, DOWN, buff=0.45, aligned_edge=LEFT)
        self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in sims], lag_ratio=0.4))


# ---------------------------------------------------------------------------------------
# 14. Training dynamics
# ---------------------------------------------------------------------------------------
class Dynamics(Base):
    def construct(self):
        self.next_slide(notes=(
            "Looking at training itself: the scores against pure MCTS stop improving after about 30 iterations. "
            "Each point is only 40 games per seed, so these curves are noisy."))
        heading = self.show_heading("Training: scores plateau, losses keep falling")
        scores = figure("main_scores.png", 10.5).move_to(DOWN * 0.3)
        note = T("Scores against pure MCTS stop improving after ~30 iterations", 24, ACCENT)
        note.next_to(scores, DOWN, buff=0.3)
        self.play(FadeIn(scores))
        self.play(FadeIn(note, shift=UP * 0.1))

        self.next_slide(notes=(
            "But both losses keep decreasing. So a lower training loss does not simply mean a stronger agent. "
            "The value loss first rises, while the games get more balanced, and then falls."))
        losses = figure("main_losses.png", 10.5).move_to(scores)
        note2 = T("… while policy and value loss keep decreasing", 24, ACCENT).move_to(note)
        self.play(FadeOut(scores), FadeIn(losses), Transform(note, note2))

        self.next_slide(notes=(
            "And the agents are still improving relative to themselves: every checkpoint beats the one ten "
            "iterations earlier, with a shrinking margin. But iteration 100 beats iteration 50 by less than these "
            "small steps add up to. One possible reason: the networks partly improve against their own play."))
        progress = figure("progress.png", 6.4).to_edge(LEFT, buff=0.7).shift(DOWN * 0.4)
        points = bullets([
            "Every checkpoint beats the one\n10 iterations earlier",
            "Margin shrinks: ~0.7 → 0.51–0.57",
            "Iteration 100 vs 50:\nMLP 0.549, CNN 0.592",
        ], size=24, buff=0.45).next_to(progress, RIGHT, buff=0.6)
        self.play(FadeOut(losses), FadeOut(note), FadeIn(progress))
        self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in points], lag_ratio=0.35))


# ---------------------------------------------------------------------------------------
# 15. Training only on new games
# ---------------------------------------------------------------------------------------
class Fresh(Base):
    def construct(self):
        self.next_slide(notes=(
            "Falling loss and flat scores could mean overfitting to the buffer: in the main runs every sample is used "
            "about 10 times. To test this, we trained the MLP with 500 games per iteration and emptied the buffer "
            "every iteration, so each sample is only used about 2 to 3 times."))
        heading = self.show_heading("Is reusing samples the problem?")

        def buffer_row(label, segments, fresh_count, color, note):
            cells = VGroup(*[Rectangle(width=0.36, height=0.5, stroke_color=BG, stroke_width=2,
                                       fill_color=color if k >= segments - fresh_count else MUTED,
                                       fill_opacity=0.9 if k >= segments - fresh_count else 0.35)
                             for k in range(segments)]).arrange(RIGHT, buff=0)
            name = T(label, 24, weight=BOLD)
            detail = T(note, 20, MUTED)
            return VGroup(name, cells, detail).arrange(DOWN, aligned_edge=LEFT, buff=0.15)

        main = buffer_row("Main runs", 20, 1, MLP_C, "buffer = last ~20 iterations, each sample used ~10×")
        fresh = buffer_row("Fresh runs", 5, 5, GOOD, "500 games, buffer emptied every iteration, used ~2–3×")
        rows = VGroup(main, fresh).arrange(DOWN, aligned_edge=LEFT, buff=0.6).to_edge(LEFT, buff=0.8).shift(UP * 0.4)
        self.play(FadeIn(main[0]), LaggedStart(*[FadeIn(c) for c in main[1]], lag_ratio=0.03), FadeIn(main[2]))
        self.play(FadeIn(fresh[0]), LaggedStart(*[FadeIn(c) for c in fresh[1]], lag_ratio=0.1), FadeIn(fresh[2]))

        self.next_slide(notes=(
            "The result: the final strength is the same. 0.733 against pure MCTS 100 compared with 0.753, "
            "and 0.940 against greedy compared with 0.929, all within the seed ranges. "
            "The value loss on the fresh data stays clearly higher, 0.43 instead of 0.33, so the main runs' value head "
            "partly fits samples it has seen many times. But that is not what limits the playing strength. "
            "Caveat: we changed the number of games and the buffer at the same time."))
        x0, length = 1.6, 4.4
        lo, hi = 0.6, 1.0

        def x_of(s):
            return x0 + length * (s - lo) / (hi - lo)

        chart = VGroup()
        for i, (opponent, main_v, fresh_v) in enumerate([
                ("vs pure MCTS 100", (0.753, 0.695, 0.818), (0.733, 0.698, 0.783)),
                ("vs greedy", (0.929, 0.907, 0.945), (0.940, 0.907, 0.978))]):
            y = -1.0 - 1.25 * i
            chart.add(T(opponent, 22).next_to([x0, y + 0.55, 0], RIGHT, buff=0))
            for (m, l, h), color, dy in [(main_v, MLP_C, 0.15), (fresh_v, GOOD, -0.15)]:
                chart.add(VGroup(Line([x_of(l), y + dy, 0], [x_of(h), y + dy, 0], color=color, stroke_width=3),
                                 Dot([x_of(m), y + dy, 0], radius=0.08, color=color),
                                 T(f"{m:.3f}", 18, color).next_to([x_of(h), y + dy, 0], RIGHT, buff=0.15)))
        scale = NumberLine(x_range=[lo, hi, 0.1], length=length, include_numbers=True, font_size=18, color=MUTED)
        scale.move_to([x0 + length / 2, -3.2, 0])
        legend = VGroup(*[VGroup(Dot(color=c), T(n, 20)).arrange(RIGHT, buff=0.12)
                          for n, c in [("main", MLP_C), ("fresh", GOOD)]]).arrange(RIGHT, buff=0.4)
        legend.next_to(chart, UP, buff=0.3).align_to(chart, LEFT)
        verdict = bullets([
            "Final strength unchanged",
            "Value loss on fresh data: 0.43 vs 0.33",
            "→ reuse is not what limits strength",
        ], size=22, buff=0.25).move_to(LEFT * 3.6 + DOWN * 2.4)
        self.play(FadeIn(legend), FadeIn(scale), LaggedStart(*[FadeIn(c) for c in chart], lag_ratio=0.15))
        self.play(LaggedStart(*[FadeIn(v, shift=RIGHT * 0.2) for v in verdict], lag_ratio=0.35))


# ---------------------------------------------------------------------------------------
# 16. Limitations and future work
# ---------------------------------------------------------------------------------------
class Outlook(Base):
    def construct(self):
        self.next_slide(notes=(
            "Limitations: our scores are only relative to weak fixed opponents; three seeds mean that many sweep "
            "differences are within noise; training was short; several hyperparameters were never tuned; "
            "and timings come from a shared machine."))
        heading = self.show_heading("Limitations and future work")
        limits = bullets([
            "Strength only relative to\nweak, fixed opponents",
            "3 seeds: many ranges overlap",
            "100 iterations, small networks",
            "lr, gradient steps, noise, sizes untuned;\none setting changed at a time",
            "Timings on a shared CPU machine",
        ], size=22, buff=0.3, dot_color=BAD)
        future = bullets([
            "Solver-based evaluation:\nshare of optimal moves",
            "Loss on unseen games; vary games\nand buffer separately",
            "Measure game variety and\nsharpness of the targets",
            "CNN without batch norm and\nskip connections",
            "More seeds, longer training",
        ], size=22, buff=0.3, dot_color=GOOD)
        left = VGroup(T("Limitations", 28, BAD, weight=BOLD), limits).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        right = VGroup(T("Future work", 28, GOOD, weight=BOLD), future).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        VGroup(left, right).arrange(RIGHT, buff=1.2, aligned_edge=UP).shift(DOWN * 0.45)
        self.play(FadeIn(left[0]))
        self.play(LaggedStart(*[FadeIn(l, shift=RIGHT * 0.2) for l in limits], lag_ratio=0.2))
        self.next_slide(notes=(
            "Future work: the most useful step would be an absolute evaluation with a Connect Four solver, "
            "measuring how often the agent plays an optimal move. Then a proper overfitting test, "
            "measurements of game variety, a CNN ablation, and more seeds and longer training."))
        self.play(FadeIn(right[0]))
        self.play(LaggedStart(*[FadeIn(f, shift=RIGHT * 0.2) for f in future], lag_ratio=0.2))


# ---------------------------------------------------------------------------------------
# 17. Conclusion
# ---------------------------------------------------------------------------------------
class Conclusion(Base):
    def construct(self):
        self.next_slide(notes=(
            "To conclude: the CNN is clearly stronger than an MLP of the same size, at about 3.5 times the training "
            "time. Exploration is the setting that matters; the number of simulations barely does. "
            "And the plateau in the scores is not caused by reusing samples. Thank you, I'm happy to take questions."))
        heading = self.show_heading("Takeaways")
        items = [
            ("CNN clearly beats an equally sized MLP", "0.655 with search, 0.708 raw, at ~3.5× training time", CNN_C),
            ("Exploration matters, search size barely", "too little exploration hurts both; simulations ±0.06", ACCENT),
            ("Scores plateau while losses fall", "training only on new games did not change final strength", GOOD),
        ]
        rows = VGroup()
        for i, (title, detail, color) in enumerate(items):
            badge = VGroup(Circle(radius=0.3, color=color, fill_color=color, fill_opacity=1),
                           T(str(i + 1), 26, BG, weight=BOLD))
            text = VGroup(T(title, 28, weight=BOLD), T(detail, 22, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            rows.add(VGroup(badge, text).arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.55).to_edge(LEFT, buff=0.9).shift(DOWN * 0.2)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.4), run_time=2)

        self.next_slide(notes="Questions.")
        board = Board(cell=0.45).move_to(RIGHT * 3.4 + DOWN * 0.3)
        self.play(FadeOut(rows), FadeOut(heading))
        self.play(FadeIn(board))
        for col, color in zip([3, 4, 4, 5, 6, 5, 5, 6, 0, 6, 6], [P1, P2] * 6):
            self.play(board.drop(col, color, run_time=0.3))
        win = VGroup(*[Circle(radius=0.42 * board.cell, color=WHITE, stroke_width=4).move_to(board.pos(5 - k, 3 + k))
                       for k in range(4)])
        self.play(Create(win))
        thanks = VGroup(T("Thank you!", 52, weight=BOLD), T("Questions?", 36, ACCENT),
                        T("github.com/julian-al-03/Connect-Four-RL", 20, MUTED))
        thanks.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(LEFT * 3.3 + DOWN * 0.3)
        self.play(FadeIn(thanks, shift=UP * 0.2))
