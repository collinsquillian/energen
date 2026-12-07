// The heading-loops slide (slide 10), shared by deck.typ (the still slide, the page of the PDF) and loops_anim.typ
// (one page per heading, which ../build.sh turns into pages/loops.gif, the picture the deck shows).
// figures/heading_loops is written by demo/heading_loops.py: a round table, a chair and a bed spun once upright,
// 36 views. Left: the object at the heading of the frame. Then its loop in each model: the whole loop faint, the part
// up to that heading in colour, the heading marked.
#import "theme.typ": *

#let loops = json("../figures/heading_loops/reads.json")
#let loops-title = [The 3D latent embeddings follow the real-world symmetries of objects]

// frame: a heading (0 to 35), or none for the still slide (heading 0, the loops whole).
#let loops-body(frame) = [
  #v(1fr)
  #context {
    let (side, view) = (116pt, 113pt)
    let h = if frame == none { 0 } else { frame }
    let dir = "../figures/heading_loops/"
    let shot(obj) = box(image(dir + "views/" + obj + "_" + str(h) + ".png", width: view))
    let front(obj) = box(image(dir + "views/" + obj + "_0.png", width: view))      // still: heading 0 in every frame
    let read(model, obj) = {
      let loop = if frame == none { model + "_" + obj } else { model + "_" + obj + "_" + str(frame) }
      image(dir + "loops/" + loop + ".png", width: side)
    }
    let label(name, note) = align(left + horizon, {
      text(font: sans, weight: "bold", size: 14pt, name)
      linebreak()
      text(font: sans, size: 10.5pt, fill: grey, note)
    })
    let rows = (("table", [Round table], [the same from\ every side]), ("chair", [Chair], [period 360°]), ("bed", [Bed], [period 180°]))
    align(left, grid(columns: (110pt, view + 5pt, view + 5pt) + (side,) * 3, column-gutter: (10pt, 14pt, 44pt, 44pt, 44pt), row-gutter: 9pt,
      align: center + horizon,
      [], head[front view], head[heading #box(width: 2.2em, align(right, str(10 * h) + "°"))], head[EBM], head[CNN, pairs], head[CNN, oracle],
      ..rows.map(((obj, name, note)) => (label(name, note), front(obj), shot(obj), ..("ebm", "pairs", "oracle").map(m => read(m, obj)))).flatten()))
  }
  #v(1fr)
  #key[The symmetry of an object #mark[dictates the number of windings] in an EBM's latent embedding.]
  #v(8pt)
  // the last slide shown (the mental-rotation slide after it is hidden)
  #align(center, text(font: sans, weight: "bold", size: 15pt, fill: ink)[Thank you. Questions?])
  #v(0pt)
]
