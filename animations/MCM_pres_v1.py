from manim import *


class SpinModelIntro(Scene):
    def make_spin(self, point):
        """An up-pointing spin arrow with a node dot at its center."""
        arrow = Arrow(
            point + DOWN * 0.58,
            point + UP * 0.58,
            buff=0,
            color=WHITE,
            stroke_width=6,
            tip_length=0.18,
        )
        dot = Dot(point, radius=0.11, color=WHITE)
        spin = VGroup(arrow, dot)
        spin.set_z_index(3)
        return spin

    def make_glow(self, point):
        """A soft, layered glow around a node."""
        glow = VGroup()
        for radius, opacity in [(0.22, 0.24), (0.38, 0.12), (0.55, 0.06)]:
            disk = Circle(
                radius=radius,
                stroke_width=0,
                fill_color=YELLOW,
                fill_opacity=opacity,
            ).move_to(point)
            glow.add(disk)
        glow.set_z_index(2)
        return glow

    def make_edge(self, start, end, color=GRAY):
        edge = Line(start, end, color=color, stroke_width=4)
        edge.set_z_index(1)
        return edge

    def construct(self):
        title = Text("Spin models", font_size=40).to_edge(UP, buff=0.3)
        phase = Text("States", font_size=32).next_to(title, DOWN, buff=0.2)
        self.play(Write(title), FadeIn(phase))

        # Show the two possible states of a single spin.
        state_spin = self.make_spin(ORIGIN)
        state_label = Text("1", font_size=30).next_to(
            state_spin, DOWN, buff=0.55
        )
        self.play(FadeIn(state_spin), Write(state_label))
        self.wait(1)

        down_label = Text("0", font_size=30).move_to(state_label)
        self.play(
            state_spin[0].animate.rotate(PI),
            Transform(state_label, down_label),
        )
        self.wait(1)

        # Switch to the interaction diagram.
        self.play(
            FadeOut(state_spin),
            FadeOut(state_label),
            Transform(
                phase,
                Text("Interactions", font_size=32).move_to(phase),
            ),
        )

        p1 = LEFT * 1.5 + DOWN * 0.15
        p2 = RIGHT * 1.5 + DOWN * 0.15
        p3 = UP * 1.45 + DOWN * 0.15

        # First order: one node, highlighted.
        spin1 = self.make_spin(p1)
        glow1 = self.make_glow(p1)
        label1 = Text("First-order interaction", font_size=28).to_edge(
            DOWN, buff=0.55
        )

        self.play(FadeIn(glow1), FadeIn(spin1), Write(label1))
        self.wait(0.8)

        # Second order: a second node and the edge joining the pair.
        spin2 = self.make_spin(p2)
        edge12 = self.make_edge(p1, p2)
        label2 = Text("Second-order interaction", font_size=28).to_edge(
            DOWN, buff=0.55
        )

        self.play(
            FadeOut(glow1),
            FadeIn(spin2),
            Create(edge12),
        )
        self.play(
            edge12.animate.set_color(YELLOW).set_stroke(width=7),
            ReplacementTransform(label1, label2),
        )
        self.wait(0.8)

        # Third order: add a third node and complete the triangle.
        spin3 = self.make_spin(p3)

        self.play(
            FadeOut(edge12),
            FadeIn(spin3))

        face = Polygon(
            p1,
            p2,
            p3,
            stroke_width=0,
            fill_color=YELLOW,
            fill_opacity=0.22,
        )
        face.set_z_index(0)

        label3 = Text("Third-order interaction", font_size=28).to_edge(
            DOWN, buff=0.55
        )
        self.play(
            FadeIn(face),
            ReplacementTransform(label2, label3),
        )
        self.wait(2)

        self.play(FadeOut(
            face,
            label3
            ))


class InteractionVectorSummary(Scene):
    def make_spin(self, point):
        arrow = Arrow(
            point + DOWN * 0.48,
            point + UP * 0.48,
            buff=0,
            color=WHITE,
            stroke_width=6,
            tip_length=0.16,
        )
        dot = Dot(point, radius=0.10, color=WHITE)
        spin = VGroup(arrow, dot)
        spin.set_z_index(3)
        return spin

    def make_hyperedge(self, points, color, opacity=0.34):
        # No visible stroke: the translucent fill represents the hyperedge.
        shape = Polygon(
            *points,
            stroke_width=0,
            fill_color=color,
            fill_opacity=opacity,
        )
        shape.set_z_index(1)
        return shape

    def make_card(self, order_label, vector_text):
        label = Text(order_label, font_size=34)
        vector = Text(vector_text, font_size=41)
        card = VGroup(label, vector).arrange(DOWN, buff=0.35)
        card.move_to(RIGHT * 4 + UP * 0.25)
        return card

    def construct(self):
        title1 = Text("Interactions", font_size=45).to_edge(UP, buff=0.3)
        title2 = Text("Model", font_size=45).to_edge(UP, buff=0.3)
        self.play(Write(title1))

        # Pentagon nodes, numbered 1–5.
        # Nodes 1, 2, 4, and 5 form the corners of the square hyperedge.
        p1 = LEFT * 5 + UP * 0.5
        p2 = LEFT * 1 + UP * 0.5
        p3 = LEFT * 3   + UP * 2
        p4 = LEFT * 2 + DOWN * 1.5
        p5 = LEFT * 4 + DOWN * 1.5
        points = [p1, p2, p3, p4, p5]

        spins = VGroup(*[self.make_spin(point) for point in points])

        offsets = [
            LEFT * 0.28 + UP * 0.20,
            RIGHT * 0.22 + UP * 0.20,
            RIGHT * 0.24,
            RIGHT * 0.22 + DOWN * 0.20,
            LEFT * 0.28 + DOWN * 0.20,
        ]
        spin_numbers = VGroup(
            *[
                Text(str(i + 1), font_size=20, color=GRAY_A).move_to(
                    points[i] + offsets[i]
                )
                for i in range(5)
            ]
        )
        spin_numbers.set_z_index(4)

        self.play(FadeIn(spins), FadeIn(spin_numbers))

        self.wait(2)

        # Define the three interactions.
        triangle = self.make_hyperedge(
            [p1, p2, p5],
            color=TEAL,
        )
        square = self.make_hyperedge(
            [p1, p5, p2, p3],
            color=GOLD,
        )

        pair_edge = Line(
            p1,
            p4,
            color=PURPLE,
            stroke_width=8,
        )
        pair_edge.set_stroke(opacity=0.85)
        pair_edge.set_z_index(2)

        # Show each interaction on its own.
        card_3body = self.make_card(
            "3-body interaction",
            "{1, 1, 0, 0, 1}",
        )
        self.play(FadeIn(triangle), FadeIn(card_3body))
        self.wait(5)
        self.play(FadeOut(triangle), FadeOut(card_3body))

        card_4body = self.make_card(
            "4-body interaction",
            "{1, 1, 1, 1, 0}",
        )
        self.play(FadeIn(square), FadeIn(card_4body))
        self.wait(2)
        self.play(FadeOut(square), FadeOut(card_4body))

        card_2body = self.make_card(
            "2-body interaction",
            "{1, 0, 0, 1, 0}",
        )
        self.play(Create(pair_edge), FadeIn(card_2body))
        self.wait(2)

        # Combined view: fade in the three interaction types one by one.
        self.play(FadeOut(pair_edge), FadeOut(card_2body), FadeOut(title1))

        # Re-create the overlays for the combined view.
        triangle_all = self.make_hyperedge(
            [p1, p2, p5],
            color=TEAL,
            opacity=0.32,
        )
        square_all = self.make_hyperedge(
            [p1, p5, p2, p3],
            color=GOLD,
            opacity=0.30,
        )
        pair_edge_all = Line(
            p1,
            p4,
            color=PURPLE,
            stroke_width=8,
        )
        pair_edge_all.set_stroke(opacity=0.85)
        pair_edge_all.set_z_index(2)

        self.play(Write(title2), FadeIn(triangle_all))
        self.play(FadeIn(square_all))
        self.play(Create(pair_edge_all))

        # Plain Text version of the final equation; no LaTeX is invoked.
        m_symbol = Text("M", font_size=45, slant=ITALIC)
        equals_sign = Text("=", font_size=45)
        vector_set = Text(
            "{{0, 1, 0, 1, 1},\n"
            "  {1, 1, 0, 1, 1},\n"
            "  {1, 0, 1, 0, 0}}",
            font_size=35,
            line_spacing=0.8,
        )

        final_equation = VGroup(
            m_symbol,
            equals_sign,
            vector_set,
        ).arrange(RIGHT, buff=0.15)
        final_equation.move_to(RIGHT * 3.5 + UP * 0.35)

        note = Text(
            "Interactions",
            font_size=22,
            color=GRAY_A,
        )
        note.move_to(RIGHT * 4.15 + DOWN)
        self.play(FadeIn(final_equation), FadeIn(note))
        self.wait(10)

import nibabel as nib
import numpy as np


class NiftiInteractionVector(Scene):
    def construct(self):
        image = nib.load("/scratch/users/P103630/plots/brain/BNA_atlas_MNI_1mm.nii.gz")
        data = np.asarray(image.dataobj)

        # Assumption: the last dimension contains the 5 vector entries.
        if data.ndim != 4 or data.shape[-1] != 5:
            raise ValueError(
                f"Expected data shaped X×Y×Z×5; got {data.shape}"
            )

        # Example: take the vector at the centre voxel.
        i, j, k = (size // 2 for size in data.shape[:3])
        vector = np.rint(data[i, j, k, :]).astype(int)

        vector_text = "{" + ", ".join(str(value) for value in vector) + "}"

        self.add(Text("Interaction vector", font_size=30).to_edge(UP))
        self.add(Text(vector_text, font_size=34))

        print("NIfTI shape:", data.shape)
        print("Selected vector:", vector)