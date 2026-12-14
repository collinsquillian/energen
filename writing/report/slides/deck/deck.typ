// The typeset slides of the PHYS 240 / NEURO 240 final presentation of 7 December 2026, after the final report
// (writing/report, two levels up).
// Numbers as of the presentation, 7 December 2026; the final report supersedes them.
// One #slide per page, in the order of ../slides.md; ../build.sh writes pages/<id>.png.
// A slide leads with a figure of the report, then its message (#key), then what supports it.
#import "theme.typ": *
#import "loops.typ": loops-title, loops-body
#show: deck

// The title page: one block, set a little above the middle of the page, at the margin of the slides.
#cover("title", {
  v(0.8fr)
  text(font: sans, weight: "bold", size: 58pt, fill: ink)[Invariant Decision Making\ using Energy-Based Models]
  v(8pt)
  text(size: 28pt, fill: grey)[Training for and probing generalizing invariances in energy-based models]
  v(64pt)
  text(font: sans, weight: "bold", size: 28pt)[Jonas Witt]
  v(-2pt)
  text(font: sans, size: 19pt, fill: grey)[PHYS 240 / NEURO 240]
  v(14pt)
  text(font: sans, size: 19pt, fill: grey)[December 7, 2026]
  v(1fr)
})

// ---------------------------------------------------------------------------------------
// The examples: two in 2D (a digit, a photograph) and two in 3D (two objects), each at seven poses
// (rotation, zoom and shift together; figures/examples, written by demo/examples.py). The first
// three of a row are poses of the kind the networks were trained on, marked by the rectangle; the
// others they never saw. `beside` is set to the right of the pictures, as high as they are.
#let reads = json("../figures/examples/reads.json")
// `from`: a step of the slide, only the columns from this one on shown, the rest hidden in place.
#let examples(beside, tile: 76pt, gap: 7pt, between: 20pt, from: none) = {
  let only = from
  let shown(body) = if only == none { body } else { hide(body) }
  let rows = reads.rows
  let n = rows.first().reads.len()
  let groups = rows.map(row => row.group).dedup()            // 2D, 3D: `between` apart
  let of(g) = rows.filter(row => row.group == g)
  let tall(m) = m * tile + (m - 1) * gap
  let pic(key, k) = {
    let body = box(stroke: 0.6pt + pale, image("../figures/examples/" + key + "_" + str(k) + ".png", width: tile))
    if from == none or k >= from { body } else { hide(body) }
  }
  let part(from, to) = stack(spacing: between, ..groups.map(g => grid(columns: (tile,) * (to - from), column-gutter: gap, row-gutter: gap,
    ..of(g).map(row => range(from, to).map(k => pic(row.key, k))).flatten())))
  let frame = 6pt
  let high = groups.map(g => tall(of(g).len())).sum() + (groups.len() - 1) * between
  let over(body) = text(font: sans, weight: "bold", size: 12pt, body)
  let names = grid(rows: groups.map(g => tall(of(g).len())), row-gutter: between, align: horizon,
    ..groups.map(g => text(font: sans, weight: "bold", size: 17pt, g)))
  grid(columns: (auto, auto, auto, 1fr), column-gutter: gap, row-gutter: 11pt, align: (right + horizon, center, center, left),
    [], shown(over[Training]), shown(over[Test]), [],
    pad(right: 4pt, shown(names)),
    box(stroke: if only == none { 1.3pt + ink } else { none }, radius: 3pt, inset: frame, part(0, reads.trained)),
    pad(y: frame, part(reads.trained, n)),
    pad(y: frame, left: 12pt, shown(beside(high))))
}

// Slide 2 comes in steps: the last column of pictures alone, then one more column from the back with every key
// up to the last four, then the whole slide. Each step is a page of its own (presenterm shows one picture per slide), with what is not
// shown yet hidden in place so that nothing moves; the steps carry the number of the slide (theme.typ, `build`).
#let related(from: none) = [
  #let only = from
  #v(0.6fr)
  #examples(from: from, high => takeaway(height: high, size: 21pt)[Feed-forward features are brittle outside the trained poses.\ \ Instead, we keep the pose in the representation and let the decision #mark[search over it at test time].])
  #v(1fr)
  // Related work: three strands in three columns, and the same three rows in each (the strand, what is known,
  // who showed it), so that the rows line up across the columns. How this work differs is said, not written.
  #{
    let strands = (
      ([Equivariant latents], [Transformations act linearly on a latent, which splits into harmonic blocks.],
       [Rao & Ruderman 1999, Cohen & Welling 2014]),
      ([Energy-based inference], [IRED learns landscapes from smooth to sharp by denoising score matching.],
       [LeCun et al. 2006, Du et al. 2024]),
      ([Human perception], [Comparison time grows with the angle, and generalization decays exponentially.],
       [Shepard & Metzler 1971, Shepard 1987]),
    )
    set par(leading: 0.5em)
    let shown(body) = if only == none { body } else { hide(body) }
    shown(grid(columns: (1fr,) * 3, column-gutter: 34pt, row-gutter: (11pt, 10pt), align: left + top,
      ..strands.map(s => text(font: sans, weight: "bold", size: 18.5pt, s.at(0))),
      ..strands.map(s => text(size: 17pt, s.at(1))),
      ..strands.map(s => text(font: sans, size: 11.5pt, fill: grey, s.at(2)))))
  }
  #v(0.6fr)]
// The steps hide the title too (in place, so nothing moves): it comes with the rest of the slide.
#build("related-6", hide[Invariant decisions need not come from invariant representations], related(from: 6))
#build("related-5", hide[Invariant decisions need not come from invariant representations], related(from: 5))
#build("related-4", hide[Invariant decisions need not come from invariant representations], related(from: 4))
#build("related-3", hide[Invariant decisions need not come from invariant representations], related(from: 3))
#slide("related", [Invariant decisions need not come from invariant representations], related())

// ---------------------------------------------------------------------------------------
// The three panels of the roadmap figure, each cut out below its own title (the titles are set
// here instead) and trimmed to its drawing: shares of the picture's width, and the same scale for
// all three. The figure is the report's Figure 1 with its landscapes plotted as matplotlib 3D axes
// (roadmap_slide.py, made by sync-figures.sh), so its shares are its own.
#let roadmap = "../figures/fig_roadmap_slide.png"
#let roads = ((0.003, 0.305), (0.340, 0.600), (0.645, 0.992))
// Under each panel, what the transformation is applied to: a latent (models 1 and 3) or the image itself (model 2).
#let acts(on) = text(size: 16.5pt)[The transformation acts on\ *#on.*]
// Slide 3 comes in steps: the first phase alone, then the second with it, then the whole slide (the third phase and
// the key). What is not shown yet is hidden in place, so nothing moves (theme.typ, `build`).
#let roadmap-slide(upto: 3) = [
  #v(1fr)
  // the three panels, a thin line in the middle of the space between two of them (as on the geometry slide)
  #let seen(k, body) = if k <= upto { body } else { hide(body) }
  #let apart(a, b, c) = (seen(1, a), [], [], seen(2, b), [], [], seen(3, c))
  #let half = 22pt
  #let wide = roads.map(r => (r.at(1) - r.at(0)) * 1fr)
  #let line(k) = if k <= upto { 0.8pt + rgb("#d5dbe1") } else { none }
  #grid(columns: (wide.at(0), half, half, wide.at(1), half, half, wide.at(2)), row-gutter: (18pt, 26pt),
    grid.vline(x: 2, stroke: line(2)), grid.vline(x: 5, stroke: line(3)),
    ..apart(step(1)[Closed-form smoothing], step(2)[Learned 2D landscapes], step(3)[Learned 3D landscapes]),
    ..apart(..roads.map(r => crop(roadmap, r.at(0), r.at(1), 0.105, 0.95))),
    ..apart(acts[the latent, a vector $z$], acts[the image, in pixel space], acts[the latent, a voxel grid $V$]))
  #v(1fr)
  #seen(3, key[Since the energy landscape is highly non-convex, #mark[we smooth the landscapes before descent].])
  #v(2pt)
]
#build("roadmap-1", [Learning annealed energy landscapes for equivariant embeddings], roadmap-slide(upto: 1))
#build("roadmap-2", [Learning annealed energy landscapes for equivariant embeddings], roadmap-slide(upto: 2))
#slide("roadmap", [Learning annealed energy landscapes for equivariant embeddings], roadmap-slide())

// ---------------------------------------------------------------------------------------
// Model I. Left: the architecture (the report's fig1b_architecture.tikz with a narrower t_ab arrow,
// sync-figures.sh) with the report's equations eq:square and eq:energy-generic under it, centred on the right column.
// Right: the two descent panels of fig_landscape side by side, under them the legend of all three
// panels and, at the far right, the accuracy panel, 1.3 times as high as the descent panels.
// The panels are parts of fig_landscape (#crop: shares of its width and height), its panel
// letters, titles and legend cut off (the panels start below 0.071 of its height, the two descent
// panels meet at 0.636 of its width) and set here instead. The headings are placed over the
// panels without taking room, so the rows centre on the pictures themselves.
#let formula(name, body) = (align(right + horizon, text(font: sans, size: 13pt, fill: grey, name)), align(left + horizon, body))
#let curve(colour, dash: none, thick: 1.8pt, long: 24pt) = box(baseline: -3.5pt, line(length: long, stroke: (paint: colour, thickness: thick, dash: dash))) + h(0.35 * long)
#let over(title, body) = block({ place(top + left, dy: -22pt, title); body })
// The width a part of a picture takes for each point of height.
#let aspect(path, x0, x1, y0, y1) = {
  let n = measure(image(path, width: 100pt))
  (x1 - x0) / ((y1 - y0) * n.height / n.width)
}
#slide("model1", phase(1)[Closed-form smoothing using the latent embedding])[
  #v(22pt)
  #v(0.6fr)
  #context {
    let land = "../figures/fig_landscape.png"
    let (top, bottom) = (0.071, 0.875)
    let parts = (original: (0.27, 0.636), smoothed: (0.636, 1.0), accuracy: (0.0, 0.27))
    let (wl, gutter, between) = (440pt, 30pt, 18pt)
    let wr = W - 2 * MX - wl - gutter
    let ratio(part) = aspect(land, ..parts.at(part), top, bottom)
    let tall = (wr - between) / (ratio("original") + ratio("smoothed"))
    let panel(part, scale: 1) = crop(land, ..parts.at(part), top, bottom, width: scale * tall * ratio(part))
    grid(columns: (wl, wr), column-gutter: gutter, align: horizon,
      {
        image("../figures/model_linear_arch.png", width: 100%)
        v(30pt)
        align(center, {
          set text(size: 22pt)
          grid(columns: (auto, auto), column-gutter: 14pt, row-gutter: 26pt,
            ..formula[equivariance][$f_theta (x_b) = rho(t_(a b)) thin f_theta (x_a)$],
            ..formula[energy][$E_theta (x, t, r) = norm(rho(t) thin f_theta (x) - r)^2$])
        })
      },
      {
        grid(columns: (auto, 1fr, auto),
          over(head[Descent on the original energy], panel("original")), [],
          over(head[Descent on the smoothed energy], panel("smoothed")))
        v(34pt)
        grid(columns: (1fr, auto), column-gutter: 24pt, align: (left + horizon, right + horizon),
          {
            text(font: sans, size: 11pt, fill: grey, grid(row-gutter: 10pt, align: left,
              [#curve(red, dash: "dashed") original energy],
              [#curve(blue, thick: 2.4pt) smoothed energy],
              [#curve(rgb("#444444")) CNN, same views],
              [#curve(rgb("#444444"), dash: "dotted") CNN + grid search]))
            v(22pt)
            head[Key takeaways]
            v(4pt)
            {
              set text(font: sans, size: 13pt, fill: ink)
              set par(leading: 0.45em)
              set list(spacing: 0.85em, body-indent: 6pt)
              [
                - *90.6%* beyond ±60°, CNN *53.3%*
                - Grid-search ceiling *90.7%*
                - *6.2°* pose error
              ]
            }
          },
          over(head[Accuracy], panel("accuracy", scale: 1.3)))
      })
  }
  #v(1fr)
  #key[Closed-form smoothing using the frequency information in the embedding #mark[repairs the search].]
  #v(2pt)
]

// ---------------------------------------------------------------------------------------
// Model II, laid out as model I. Left: the architecture of the report's annealed model
// (fig1c_annealed, its landscapes on the right left out) with the report's slope loss (eq:slope) under it.
// Right: the three panels of fig_annealed (MNIST, one operator leaves its span), their letters,
// titles and legend cut off (panels between 0.055 and 0.575 of its height, split at 0.404 and 0.707
// of its width); under them the legend of the panels and the bars, and the accuracy beyond the spans
// on the four image sets. The bars take the colours of the lines, so one legend names both.
#let cnn-views = rgb("#444444")
#let cnn-every = rgb("#9aa5b1")
// One data set: accuracy within the training spans and beyond them (%, as of 7 December 2026), a column
// each; the bars in the order of the legend: the annealed EBM with four starts (pose given), the same without
// descent (u = 0), the CNN on the same views, the CNN trained on every pose.
#let group(name, ..rows, labels: false, styles: ((blue, true), (red, false), (cnn-views, false), (cnn-every, false))) = {
  let one(value, colour, strong) = bar([], value, colour: colour, strong: strong, width: 62pt, name: 0pt)
  grid(columns: (auto, auto), column-gutter: 8pt, row-gutter: 2pt,
    grid.cell(colspan: 2, pad(bottom: 2pt, head(name))),
    ..if labels != false { (if labels == true { ([within], [beyond]) } else { labels }).map(l => pad(left: 6pt, text(font: sans, size: 10pt, fill: grey, l))) },
    ..rows.pos().zip(styles).map(((row, style)) => row.map(v => one(v, ..style))).flatten())
}
#slide("model2", phase(2)[Learned 2D landscapes: combined rotation, zoom and shift operation])[
  #v(22pt)
  #v(0.6fr)
  #context {
    let ann = "../figures/fig_annealed.png"
    let (top, bottom) = (0.055, 0.575)
    let parts = (rotation: (0.0, 0.404), zoom: (0.404, 0.707), shift: (0.707, 1.0))
    let (wl, gutter, between) = (440pt, 30pt, 14pt)
    let wr = W - 2 * MX - wl - gutter
    let ratio(part) = aspect(ann, ..parts.at(part), top, bottom)
    let tall = (wr - 2 * between) / (ratio("rotation") + ratio("zoom") + ratio("shift"))
    let panel(part) = crop(ann, ..parts.at(part), top, bottom, width: tall * ratio(part))
    grid(columns: (wl, wr), column-gutter: gutter, align: horizon,
      {
        image("../figures/model_annealed_arch.png", width: 100%)
        v(36pt)
        align(center, {
          set text(size: 21pt)
          grid(columns: (auto, auto), column-gutter: 14pt, row-gutter: 22pt,
            ..formula[score matching][$cal(L)_"slope" = norm(partial_u F_theta^k (x, tilde(u)) - epsilon)^2$],
            [], align(left, $tilde(u) = u^star + sigma_k thin epsilon$))
        })
      },
      {
        grid(columns: (auto, 1fr, auto, 1fr, auto),
          over(head[Rotation], panel("rotation")), [],
          over(head[Zoom], panel("zoom")), [],
          over(head[Shift], panel("shift")))
        v(14pt)
        align(center, text(font: sans, size: 10.5pt, fill: grey)[
          #curve(blue, thick: 2.4pt, long: 16pt) energy descent #h(9pt)
          #curve(red, dash: "dashed", long: 16pt) without descent #h(9pt)
          #curve(cnn-views, long: 16pt) CNN, same views #h(9pt)
          #curve(cnn-every, dash: "dotted", thick: 2.4pt, long: 16pt) CNN, oracle])
        v(30pt)
        let ds(name, err) = [#name #text(weight: "regular", size: 10pt, fill: grey)[(#err)]]
        over(head[Accuracy within and beyond the spans (%)],
          grid(columns: (1fr, 1fr), row-gutter: 14pt, column-gutter: 18pt, align: left,
            group(ds([MNIST], [6.3°]), (96.6, 96.3), (95.9, 58.7), (99.0, 69.6), (96.8, 96.6), labels: true),
            group(ds([STL-10, 96 px], [11.6°]), (63.0, 62.2), (56.6, 39.4), (57.3, 41.7), (55.3, 55.1), labels: true),
            group(ds([KMNIST], [2.7°]), (93.4, 91.7), (79.4, 36.9), (95.6, 45.1), (92.8, 91.5)),
            group(ds([CIFAR-10], [2.5°]), (79.3, 78.0), (72.6, 46.9), (83.5, 58.5), (79.3, 78.7))))
      })
  }
  #v(1fr)
  #key[Trained only within the training range, our EBM beats a CNN baseline and #mark[matches the oracle CNN].]
  #v(2pt)
]

#strip("live2", [Live: the trained model un-warps six digits])

// ---------------------------------------------------------------------------------------
#let clip-col = rgb("#756bb1")
#let claude-col = rgb("#c51b8a")
#let haiku-col = rgb("#ef8fc4")
#slide("model3", phase(3)[Learned 3D landscapes: combined rotation, zoom and shift operation])[
  #v(22pt)
  #v(0.6fr)
  #context {
    let (wl, gutter, between) = (470pt, 30pt, 16pt)
    let wr = W - 2 * MX - wl - gutter
    let half = (wr - between) / 2
    let legend(..rows, gaps: 9pt) = text(font: sans, size: 10.5pt, fill: grey, grid(row-gutter: gaps, align: left, ..rows))
    grid(columns: (wl, wr), column-gutter: gutter, align: horizon,
      {
        image("../figures/model_volumetric_arch.png", width: 100%)
        v(40pt)
        // The report's eq:joint, its first line, without the average over the twelve headings.
        align(center, {
          text(size: 24pt)[$E_theta^tau (x, g, c) = [h_theta (W_g f_theta (x), tau)]_c$]
        })
      },
      {
        let panel(path) = image(path, width: half)
        grid(columns: (half, 1fr, half),
          over(head[Accuracy by tilt], panel("../figures/model3_tilt.png")), [],
          over(head[Pose undone], panel("../figures/model3_upright.png")))
        v(16pt)
        grid(columns: (half, 1fr, half), align: (left + top, left, left + top),
          // in groups: the EBM with and without descent, the two CNNs, the pretrained models
          legend(gaps: (9pt, 22pt, 9pt, 22pt, 9pt, 9pt),
            [#curve(blue, thick: 2.4pt, long: 18pt) energy descent],
            [#curve(red, dash: "dashed", long: 18pt) without descent],
            [#curve(cnn-views, long: 18pt) CNN, same views],
            [#curve(cnn-every, dash: "dotted", thick: 2.4pt, long: 18pt) CNN, oracle],
            [#curve(clip-col, long: 18pt) CLIP ViT-L/14],
            [#curve(claude-col, dash: "dashed", long: 18pt) Claude Opus 5.5],
            [#curve(haiku-col, dash: "dotted", thick: 2pt, long: 18pt) Claude Haiku 5.5]),
          [],
          {
            legend(
              [#curve(blue, thick: 2.4pt, long: 18pt) tilt],
              [#curve(blue, dash: "densely-dashed", long: 18pt) tilt, zoom and shift])
            v(26pt)
            head[Key takeaways]
            v(4pt)
            {
              set text(font: sans, size: 13pt, fill: ink)
              set par(leading: 0.45em)
              set list(spacing: 0.85em, body-indent: 6pt)
              [
                - *86.2%* of tilted views stood upright
                - *3.0°* pose error
                - Energy descent: *3.2M* parameters
                - CNN, oracle: *6.0M* parameters
              ]
            }
          })
      })
  }
  #v(1fr)
  #key[With training views of only up to 30°, descent #mark[recovers 86% of tilted views].]
  #v(2pt)
]

#strip("live3", [Live: righting tilted objects in 3D])

// ---------------------------------------------------------------------------------------
#let sphere-side = 288pt
#let ring-side = 326pt
#slide("geometry", [Energy descent turns tilted 3D objects to their upright position])[
  #v(1fr)
  #context {
    let half = 14pt                               // half the space between two columns, a thin line in its middle
    let wr = W - 2 * MX - sphere-side - ring-side - 4 * half
    // Unseen objects, every view of the test within the spans and beyond them together (27,930 views; Claude Opus
    // 5.5 on 2,000 of them), from the runs as of 7 December 2026 (the final report's tab_sim3d has later numbers). Without descent: the same model read at the pose
    // it is given (u = 0).
    let row(label, value, colour, strong: false) = bar(label, value, colour: colour, strong: strong, width: 106pt, name: 104pt)
    grid(columns: (sphere-side, half, half, ring-side, half, half, wr), row-gutter: 8pt,
      align: left + bottom,
      grid.vline(x: 2, stroke: 0.8pt + rgb("#d5dbe1")),
      // <sphere-at>: where the sphere is on the page, for its animation (demo/flow.py plays it there in a loop)
      align(center + horizon, box({ context [#metadata((here().position(), sphere-side)) <sphere-at>]; image("../figures/sphere_flow.png", width: sphere-side) })), [], [],
      align(center + horizon, {
        image("../figures/geom_ring.png", width: ring-side)
        v(4pt)
        // the ends of the descents, here and on the sphere: filled where the object was classified correctly, hollow where not
        let dot(fill) = box(baseline: -1.5pt, circle(radius: 3.4pt, fill: fill, stroke: 1.1pt + blue))
        text(font: sans, size: 10.5pt, fill: grey)[#dot(blue) classified correctly #h(18pt) #dot(white) classified incorrectly]
      }), [], [],
      align(left + horizon, {
        head[Accuracy on unseen 3D objects (%)]
        v(10pt)
        // in groups: the EBM with and without descent, the two CNNs, the pretrained models
        grid(row-gutter: (5pt, 16pt, 5pt, 16pt, 5pt, 5pt),
          row([energy descent], 89.0, blue, strong: true),
          row([without descent], 43.1, red),
          row([CNN, oracle], 82.7, cnn-every),
          row([CNN, same views], 69.6, cnn-views),
          row([CLIP ViT-L/14], 73.4, clip-col),
          row([Claude Opus 5.5], 67.7, claude-col),
          row([Claude Haiku 5.5], 56.8, haiku-col))
        v(22pt)
        head[Key takeaways]
        v(6pt)
        set text(font: sans, size: 14pt, fill: ink)
        set list(spacing: 1.1em, body-indent: 6pt)
        [
          - *4 in 5* tilted objects end upright
          - Correct: *93%* upright, *42%* on a side
          - Highest accuracy below and above *30°* tilt
        ]
      }))
  }
  #v(1fr)
  #key[Whenever descent returns the object to upright, the EBM's #mark[classification accuracy is significantly higher].]
  #v(2pt)
]

// ---------------------------------------------------------------------------------------
// Heading loops (loops.typ): the still slide, the page of the PDF. The deck shows pages/loops.gif instead, the same
// slide once per heading (loops_anim.typ, joined by ../build.sh), played in a loop.
#slide("loops", loops-title, loops-body(none))
