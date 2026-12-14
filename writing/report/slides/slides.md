---
# The deck has two kinds of slides.
#
# Typeset slides: one picture each, pages/<id>.png, set by typst from deck/deck.typ in the
# report's fonts (Times, Helvetica headings). A terminal draws every character in a cell of
# the same width, so text in those fonts can only be shown as a picture; ./build.sh makes
# them (present.sh and export-pdf.sh call it). To change a slide, edit deck/deck.typ.
#
# Live slides: a code block alone, no title. Ctrl+E runs the block, which takes the terminal
# while it runs and prints the slide there as a terminal session (demo/page.py).
#
# No margin here: a page is the shape of the window and carries its margins and its slide
# number itself (deck/theme.typ says how they come out equal on all four sides).
theme:
  override:
    default:
      # (percent, as the base theme says it: a `fixed` beside it is refused)
      margin:
        percent: 0
      colors:
        background: "ffffff"
        foreground: "1a1a1a"
    # No footer: the slide number is part of every typeset page, and a live slide draws its
    # own once it runs (demo/page.py). presenterm's count would be off, as slide 2 comes in
    # steps that are slides of their own here but keep one number.
    footer:
      style: empty
    # The code of a live slide: centred, as wide as the typeset pages are inside their margin.
    code:
      alignment: center
      minimum_size: 94
      minimum_margin:
        percent: 3
      theme_name: GitHub
      padding:
        horizontal: 2
        vertical: 1
    # The screen of a live block (and, in the PDF, its last frame as plain output).
    pty_output:
      colors:
        background: "ffffff"
        foreground: "1a1a1a"
    execution_output:
      colors:
        foreground: "1a1a1a"
        background: "ffffff"
      status:
        running:
          foreground: "6c757d"
        success:
          foreground: "6c757d"
        failure:
          foreground: "1a1a1a"
        not_started:
          foreground: "6c757d"
      padding:
        horizontal: 0
        vertical: 0
---

<!--
Sets the Kitty window title (read by present.sh). presenterm ignores
multi-line comments, so this stays inert in the deck.
window-title: Invariant Decision Making using EBMs — Jonas Witt
-->

<!--
Final presentation of the PHYS 240 / NEURO 240 project, 7 December 2026, kept as presented.
Numbers as of the presentation, 7 December 2026; the final report (writing/report) supersedes them.
10 slides:

  1      title
  2      examples of the problem (shown in steps, a column at a time from the back), and the three
         strands of related work
  3      the three models (shown in steps)
  4      model I:   architecture and formulas left, results right
  5-6    model II:  the same layout, then LIVE
  7-8    model III: the same layout, then LIVE
  9      where the descents end on the sphere, and accuracy against the baselines
  10     heading loops (an animation), then thank you and questions

Notes are comments of two or more lines of text, like this one: presenterm
reads a comment with a single line of text as a command and stops on one it
does not know.
-->

<!-- no_footer -->
![image:width:100%](pages/title.png)

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/related-6.png)

<!--
Build step: the next slide in parts, one more column of pictures from the back with every key. It keeps the
slide's number (deck/theme.typ, `build`; demo/page.py does not count it).
-->

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/related-5.png)

<!--
Build step: one more column of pictures from the back,
as the first step of this slide says.
-->

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/related-4.png)

<!--
Build step: one more column of pictures from the back,
as the first step of this slide says.
-->

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/related-3.png)

<!--
Build step: one more column of pictures from the back,
as the first step of this slide says.
-->

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/related.png)

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/roadmap-1.png)

<!--
Build step: the next slide in parts, the first phase alone, then the second with it, then the whole slide.
It keeps the slide's number (deck/theme.typ, `build`; demo/page.py does not count it).
-->

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/roadmap-2.png)

<!--
Build step: the second phase with the first,
as the first step of this slide says.
-->

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/roadmap.png)

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/model1.png)

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/model2.png)

<!-- end_slide -->

<!--
Live. Ctrl+E loads the MNIST run of the report (annealed_supervised, seed 0) and its
CNN baseline, moves six test digits far beyond the training span in rotation, zoom and shift
together (the poses: see "Picking the poses" below), descends on each and
replays the six descents side by side (demo/live.py). The block takes the terminal while
it runs (`+acquire_terminal`) and prints a terminal session there in Kitty's own text
(demo/page.py): it echoes the code as it runs and prints the digits (pictures on the cell
grid), the CNN's reads and the descent below it. A key jumps to the last frame, the next key
returns to the deck, Ctrl+E runs the block again, also after it has ended (page.py touches
slides.md when a block ends, so presenterm reloads and the block can run again).
To improvise: change the digits or the poses, save, and press Ctrl+E again.
Picking the poses: as for the examples of slide 2 (demo/examples.py). Each pose is beyond the
trained span in all three (span: ±60°, zoom 1/1.3 to 1.3, shift 3 px) and inside what the report
tests (zoom 0.55 to 1.5, shift up to 6 px). On 600 random poses of this kind of the same six test
images the descent read 90% right and the CNN 30%. The six were chosen among those the descent
reads right and the CNN does not.
-->

```python +exec +acquire_terminal
/// from live import load, views, watch
ebm = load("annealed_supervised")
cnn = load("cnn_annealed_views")
digits = views(digits=[4, 7, 2, 9, 5, 3],
               rotation=[130, -135, 165, -175, -115, 150],
               zoom=[1.4, 0.65, 1.35, 1.4, 0.6, 0.55],
               shift=[(4, -1), (-4, 2), (3, 3), (-5, 2), (6, 0), (0, -4)])
watch(digits, ebm.descend(digits), also=cnn)
```

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/model3.png)

<!-- end_slide -->

<!--
Live. Ctrl+E loads the volumetric run of the report (sim3d_vol_extrap_128_long, seed 0)
and the usual CNN, draws six held-out objects tilted, zoomed and shifted beyond the training
span (the poses: see "Picking the poses" below), descends on each from
six starts and replays the chosen descents side by side (demo/live3d.py), in the same
terminal session as the digits: the views as given, the CNN's reads, what the model's decoder
draws of its latent on the way (32 pixels), and each object itself rendered at that same pose.
Classes: bathtub, bed, chair, desk, dresser, monitor, night_stand, sofa, table, toilet;
`index=` picks other objects of the classes, `tilt=` any angle up to 180, `zoom=` and `shift=`
(pixels of a 32-pixel view), each one for all or one a view.
Picking the poses: tilt beyond the 30° of the labels, zoom and shift beyond 1.3 and 3 px, inside
what the report tests (zoom 0.6 to 1.45, shift up to 5 px). On 240 random poses of this kind of
the same six objects the descent read 76% right and the CNN 30%. This desk is the hard one (2 of
40 right), so it stays in as the miss: the run shows 5 of 6, near that rate.
-->

```python +exec +acquire_terminal
/// from live3d import load, views, watch
ebm = load("sim3d_vol_extrap_128_long")
cnn = load("sim3d_cnn_usual_128")
xs = views(["chair", "desk", "sofa", "toilet", "monitor", "table"],
           tilt=[130, 120, 165, 145, 140, 155],
           zoom=[0.65, 1.4, 1.35, 0.7, 1.4, 0.7],
           shift=[(2, 5), (-4, -2), (-1, -4), (-4, -2), (4, 2), (3, 2)])
watch(xs, ebm.descend(xs), also=cnn)
```

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/geometry.png)

<!-- end_slide -->

<!-- no_footer -->
![image:width:100%](pages/loops.png)

<!--
The slide plays on its own, in a loop, while it is shown: demo/flow.py (started by present.sh) draws the
frames of demo/loops_gif.py over this page, deck/loops.typ set once per heading (deck/loops_anim.typ).
The same animation is pages/loops.gif. The PDF has the still slide.
-->
