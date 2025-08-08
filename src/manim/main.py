import numpy as np

from manim import BLACK, ORIGIN, UP, WHITE, Scene, Tex, Text, Unwrite, Write


class Main(Scene):
    def introduction(self):
        self.camera.background_color = WHITE
        # Liste des équations au format LaTeX
        # Créer des objets Tex pour chaque équation
        Author = Text(
            "Mathematical\nCoincidence",
            color=BLACK,
            font_size=60,
        )
        Title = Text("How to compute coincidences ?", color=BLACK)

        # Author.move_to((0, 0, 0))
        self.play(Write(Author))
        self.wait(1)
        self.play(Unwrite(Author, reverse=False))
        self.play(Write(Title))
        self.wait(2)
        self.play(Unwrite(Title, reverse=False))

    def construct(self):
        self.introduction()
