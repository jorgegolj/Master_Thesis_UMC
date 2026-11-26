"""A simple Manim scene: static cortical image + changing symbolic networks.

Prepare a clean lateral cortex screenshot named `brain_cortex.png` (or set
CORTEX_IMAGE). The image can be exported once from MNE Brain or FSLeyes.
This animation itself requires only Manim and the image; it does not render
NIfTI/VTK geometry and does not use MathTex.

Render:
  manim -pql static_cortex_connectivity.py StaticCortexConnectivity

Adjust NODE_LAYOUT if the markers do not align with your particular screenshot.
"""

import os
import random
from pathlib import Path

import numpy as np
from manim import *


CORTEX_IMAGE = Path(os.environ.get("CORTEX_IMAGE", "brain_cortex.png"))
RANDOM_SEED = 47
N_MODELS = 4
EDGES_PER_MODEL = 8

# Normalized coordinates within the displayed image: (x fraction, y fraction).
# This 18-node layout gives a readable symbolic spread across a lateral cortex.
# Tune these coordinates to match the margins and orientation of your image.
NODE_LAYOUT = [
    (-0.36, 0.00), (-0.31, 0.15), (-0.23, 0.25), (-0.11, 0.30),
    ( 0.04, 0.31), ( 0.19, 0.26), ( 0.30, 0.17), ( 0.37, 0.04),
    ( 0.34,-0.11), ( 0.25,-0.23), ( 0.12,-0.29), (-0.03,-0.30),
    (-0.18,-0.26), (-0.30,-0.17), (-0.20, 0.03), (-0.06, 0.10),
    ( 0.12, 0.09), ( 0.22,-0.08),
]

EDGE_COLORS = [TEAL, GOLD, PURPLE, BLUE, GREEN, RED]
HYPEREDGE_COLORS = [TEAL, GOLD]


def fit_image(image, max_width, max_height):
    """Scale an image to fit a box without changing its aspect ratio."""
    scale = min(max_width / image.width, max_height / image.height)
    image.scale(scale)
    return image


class StaticCortexConnectivity(Scene):
    def make_node_group(self, image):
        points = [
            image.get_center()
            + RIGHT * (x_fraction * image.width)
            + UP * (y_fraction * image.height)
            for x_fraction, y_fraction in NODE_LAYOUT
        ]

        node_mobjects = []
        for index, point in enumerate(points):
            # Alternating up/down arrows retain the binary-spin visual motif.
            direction = UP if index % 2 == 0 else DOWN
            arrow = Arrow(
                point - direction * 0.105,
                point + direction * 0.105,
                buff=0,
                color=WHITE,
                stroke_width=2.4,
                tip_length=0.07,
            )
            dot = Dot(point, radius=0.045, color=WHITE)
            arrow.set_z_index(3)
            dot.set_z_index(4)
            node_mobjects.extend([arrow, dot])

        group = VGroup(*node_mobjects)
        group.set_z_index(3)
        return group, points

    def make_pattern(self, points, model_index):
        rng = random.Random(RANDOM_SEED + model_index)
        pattern = VGroup()
        all_pairs = [
            (i, j)
            for i in range(len(points))
            for j in range(i + 1, len(points))
        ]
        rng.shuffle(all_pairs)

        # Sparse pairwise edges.
        for edge_index, (i, j) in enumerate(all_pairs[:EDGES_PER_MODEL]):
            edge = Line(
                points[i],
                points[j],
                color=EDGE_COLORS[(edge_index + model_index) % len(EDGE_COLORS)],
                stroke_width=2.6,
            )
            edge.set_stroke(opacity=0.78)
            edge.set_z_index(1)
            pattern.add(edge)

        # One translucent triangular and one quadrilateral hyperedge.
        for size, color in zip((3, 4), HYPEREDGE_COLORS):
            chosen = rng.sample(range(len(points)), size)
            chosen_points = np.array([points[i] for i in chosen], dtype=float)
            center = chosen_points.mean(axis=0)
            angles = np.arctan2(
                chosen_points[:, 1] - center[1],
                chosen_points[:, 0] - center[0],
            )
            ordered_points = chosen_points[np.argsort(angles)]
            patch = Polygon(
                *ordered_points,
                stroke_color=color,
                stroke_width=1.3,
                stroke_opacity=0.62,
                fill_color=color,
                fill_opacity=0.16,
            )
            patch.set_z_index(1)
            pattern.add(patch)

        pattern.set_z_index(1)
        return pattern

    def construct(self):
        if not CORTEX_IMAGE.exists():
            raise FileNotFoundError(
                f"Could not find {CORTEX_IMAGE}. Set CORTEX_IMAGE to a static "
                "cortical PNG/JPG exported from MNE Brain, FSLeyes, or another viewer."
            )

        cortex = ImageMobject(str(CORTEX_IMAGE))
        fit_image(
            cortex,
            max_width=config.frame_width - 0.5,
            max_height=config.frame_height - 1.2,
        )
        cortex.move_to(UP * 0.30)
        cortex.set_z_index(-5)
        self.add(cortex)

        nodes, points = self.make_node_group(cortex)
        self.add(nodes)

        question = Text(
            "How do we choose a model?",
            font_size=30,
            color=WHITE,
        ).to_edge(DOWN, buff=0.20)
        question.set_z_index(5)
        self.add(question)

        self.wait(1.0)

        # Each illustrative random connectivity model appears on the same
        # stationary cortex, then fades out before the next model appears.
        for model_index in range(N_MODELS):
            pattern = self.make_pattern(points, model_index)
            self.play(FadeIn(pattern), run_time=0.7)
            self.wait(1.6)
            self.play(FadeOut(pattern), run_time=0.7)

        self.wait(1.0)


if __name__ == "__main__":
    print(
        "Use Manim to render this scene, for example:\n"
        "manim -pql static_cortex_connectivity.py StaticCortexConnectivity"
    )
