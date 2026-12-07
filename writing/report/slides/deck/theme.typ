// The look of the typeset slides: the report's fonts (Times, Helvetica for headings, Computer
// Modern for mathematics), its colours, and the few building blocks the slides are made of.
// A slide is a page of 964 x 600 pt, the shape of the presenting window (106 x 33 cells);
// ../build.sh turns every page into pages/<id>.png.
//
// Margins. presenterm draws a page 100 cells wide and 31 high (it keeps 5% of the width free),
// which leaves 3 cells on either side and, below the one empty row every slide starts with,
// 1 row above and below: 42 and 28 pt of a 1484 x 924 pt window. The page's own margins make
// up the difference (MX, MY below, times 1.45 on the screen), so the content ends about 57 pt
// from all four edges of the window. Change them together (MY = MX + 10 pt keeps them equal).
// The slide number stands in the bottom margin; the two live slides get theirs from
// presenterm's footer (slides.md), on the window's last row.

#let navy = rgb("#1d3557")
#let blue = rgb("#1f6fd0")
#let red = rgb("#c8443c")
#let grey = rgb("#6c757d")
#let pale = rgb("#d5dbe1")
#let mist = rgb("#f1f3f5")
#let ink = rgb("#1a1a1a")
#let sans = "Helvetica"
#let serif = "Times"
#let W = 964pt
#let H = 600pt
#let MX = 10pt
#let MY = 20pt

#let number-size = 14pt                      // the slide number, bottom right

#let deck(body) = {
  set page(width: W, height: H, margin: (x: MX, y: MY), fill: white, footer-descent: 5pt,
    footer: context align(right, text(font: sans, size: number-size, fill: grey,
      str(counter(page).get().first()) + " / " + str(counter(page).final().first()))))
  set text(font: serif, size: 17pt, fill: ink, lang: "en")
  set par(leading: 0.5em, spacing: 0.75em)
  show math.equation: set text(font: "New Computer Modern Math")
  set list(marker: text(fill: grey, sym.bullet), body-indent: 7pt, spacing: 0.6em)
  body
}

#let heading-line(title, tag) = {
  grid(columns: (1fr, auto), align: (left + bottom, right + bottom),
    text(font: sans, weight: "bold", size: 25pt, fill: ink, title),
    if tag != none { text(font: sans, size: 11pt, fill: grey, tag) })
  v(6pt)
}

// A slide: `id` names its PNG (build.sh reads it from this file), `tag` is the small label on the right.
#let slide(id, title, body, tag: none) = page({
  heading-line(title, tag)
  v(2pt)
  block(width: 100%, height: 1fr, body)
})

// A step of the slide after it (a slide shown in parts, one picture per key in presenterm): it does not count as a
// page, and carries the number of that slide. Left out of the PDF, which shows the slide whole.
#let build(id, title, body) = if sys.inputs.at("export", default: none) == none {
  page(footer: context align(right, text(font: sans, size: number-size, fill: grey,
      str(counter(page).get().first() + 1) + " / " + str(counter(page).final().first()))), {
    counter(page).update(n => n - 1)
    heading-line(title, none)
    v(2pt)
    block(width: 100%, height: 1fr, body)
  })
}

// A page laid out by hand (the title page).
#let cover(id, body) = page(footer: none, body)

// The title of a live slide alone, as a strip: presenterm shows the code under it, and when the
// block runs it draws the whole slide itself, with this strip on top (demo/page.py).
// 58 pt of page are 3 rows of the window, so the strip is drawn at its own size.
// For the PDF (export-pdf.sh passes `export`) the page is the last frame of the block instead,
// which export-pdf.sh has just had it save.
#let exported = sys.inputs.at("export", default: none)
#let strip(id, title, tag: none) = if exported == none {
  page(height: 58pt, margin: (top: MY, x: MX, bottom: 0pt), footer: none, heading-line(title, tag))
} else {
  page(margin: 0pt, footer: none, image("/pages/.export-" + id + ".png", width: 100%, height: 100%))
}

// Text is black or grey throughout; colour is kept for the marks of figures (bars, crosses).
#let ours(body) = text(weight: "bold", body)
#let bad(body) = text(fill: grey, weight: "bold", body)
#let dim(body) = text(fill: grey, body)
#let head(body) = text(font: sans, weight: "bold", size: 12.5pt, fill: ink, body)
#let small(body) = text(size: 14pt, body)

// The message of a slide, set apart in a grey box. The accent is the one colour of the deck's own
// (the figures keep theirs), used the way a marker is: #mark draws it behind the few words of a
// message that carry it, and #step behind the numbers of a sequence. `height` makes the box as
// high as what stands beside it, with the text in its middle.
#let accent = rgb("#a8e6cf")
#let mark(body) = highlight(fill: accent, top-edge: "ascender", bottom-edge: "descender", extent: 1.5pt, radius: 2pt, body)
#let key(body, height: auto, size: 19.5pt) = block(width: 100%, height: height, fill: mist, inset: (x: 14pt, y: 10pt),
  radius: 3pt, align(horizon, text(size: size, weight: "bold", body)))
#let takeaway(body, height: auto, size: 19pt) = key(body, height: height, size: size)
// A numbered heading: the number on the accent colour, then the name.
#let step(number, body, size: 14.5pt) = {
  box(fill: accent, radius: 2.5pt, inset: (x: 0.42 * size, y: 0.24 * size), baseline: 0pt,
    text(font: sans, weight: "bold", size: size, fill: ink, str(number)))
  h(0.5 * size)
  text(font: sans, weight: "bold", size: size, fill: ink, body)
}

// Columns of equal width; a column with a small heading.
#let cols(..items, gutter: 26pt, widths: none) = grid(
  columns: if widths == none { (1fr,) * items.pos().len() } else { widths }, gutter: gutter, ..items.pos())
// A slide title that opens with the number and name of one of the three models, as the roadmap slide sets them.
#let phase(number, body) = step(number, size: 25pt, body)

#let point(title, body, size: 15.5pt) = {
  text(font: sans, weight: "bold", size: 12.5pt * (size / 15.5pt), fill: ink, title)
  v(-5pt)
  set text(size: size)
  body
}

#let fig(path, width: 100%, height: auto) = align(center, image(path, width: width, height: height))

// A number worth remembering, and what it is.
#let stat(value, label, colour: ink, size: 31pt) = align(center, {
  text(font: sans, weight: "bold", size: size, fill: colour, value)
  v(-0.42 * size)
  text(size: 13.5pt, fill: grey, label)
})

// A part of a picture: from x0 to x1 of its width and y0 to y1 of its height (shares, 0 to 1),
// drawn `width` wide. For the panels of the report's figures; if a figure's layout changes,
// the shares in deck.typ have to follow.
#let crop(path, x0, x1, y0, y1, width: 100%) = layout(size => {
  let w = if type(width) == ratio { size.width * width } else { width }
  let natural = measure(image(path, width: 100pt))
  let full = w / (x1 - x0)
  let high = full * (natural.height / natural.width)
  // the picture is given its whole size (or it would fit itself to the box) and moved under the box
  block(clip: true, width: w, height: high * (y1 - y0), align(top + left, move(dx: -x0 * full, dy: -y0 * high, image(path, width: full, height: high))))
})

// One horizontal bar with its label and value.
#let bar(label, value, colour: blue, width: 150pt, name: 108pt, strong: false) = grid(
  columns: (name, width, 36pt), column-gutter: 6pt, align: (right + horizon, left + horizon, left + horizon),
  text(font: sans, size: 10.5pt, weight: if strong { "bold" } else { "regular" }, label),
  box(width: 100%, height: 10.5pt, fill: mist, align(left, box(width: value * 1%, height: 100%, fill: colour))),
  text(font: sans, size: 10.5pt, weight: if strong { "bold" } else { "regular" }, fill: ink,
    if calc.fract(value) == 0 { str(calc.trunc(value)) + ".0" } else { str(value) }),
)

// A box of a diagram and the arrow between two of them.
#let node(body, colour: grey, fill: white, width: auto) = box(width: width, inset: (x: 10pt, y: 10pt), radius: 5pt,
  stroke: 1.3pt + colour, fill: fill, align(center, text(font: sans, size: 14.5pt, body)))
#let to = box(inset: (x: 3pt), text(size: 22pt, fill: grey, sym.arrow.r))

// The colour of a curve in a figure, for a legend: a short line of that colour.
#let swatch(colour) = box(width: 12pt, height: 2.6pt, fill: colour, baseline: -2.5pt) + h(3pt)
