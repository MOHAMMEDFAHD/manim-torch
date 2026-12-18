# manim-torch

Animations of what PyTorch does inside, made with Manim Community: tensor
memory and views, broadcasting, reductions, linear maps and autograd. Every
number on screen comes from PyTorch itself when the scene renders.

Install it with `pip install manim-torch`, then see the [gallery](gallery.md)
for the films and their notebooks. On Linux and Google Colab, install the
Pango and Cairo headers first, or pip can't build ManimPango:

```text
!apt-get -qq install -y libcairo2-dev libpango1.0-dev pkg-config
!pip install manim-torch
```

```{toctree}
:maxdepth: 2

gallery
film_standard
adding_a_film
api
trace_schema
decisions
```
