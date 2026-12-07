// The frames of pages/loops.gif: the heading-loops slide once per heading (loops.typ), with the number the slide
// has in the deck (`number` and `total`, given by ../build.sh). ../build.sh compiles this file and joins the pages.
#import "theme.typ": *
#import "loops.typ": loops, loops-title, loops-body
#show: deck

#let number = sys.inputs.at("number", default: "?") + " / " + sys.inputs.at("total", default: "?")
#for f in range(loops.frames) {
  page(footer: align(right, text(font: sans, size: number-size, fill: grey, number)), {
    heading-line(loops-title, none)
    v(2pt)
    block(width: 100%, height: 1fr, loops-body(f))
  })
}
