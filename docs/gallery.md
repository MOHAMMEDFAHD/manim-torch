# Gallery

Each film is one file in the `gallery/` folder of the repository, named by its
concept ID. Every number a film shows is computed by PyTorch when it renders,
and its subtitles are saved next to the video as a WebVTT caption file.

| ID | Film | File |
| --- | --- | --- |
| T.04 | Strides and memory layout | `gallery/t04_strides.py` |
| T.08 | Broadcasting | `gallery/t08_broadcasting.py` |

## Render a film

From the repository root, after installing the package:

```bash
manim -qm gallery/t04_strides.py StridesFilm
```

`-qm` renders at 720p. Use `-ql` for a quick 480p check or `-qh` for 1080p.
The video and its `.vtt` captions are written under `media/videos/`.
