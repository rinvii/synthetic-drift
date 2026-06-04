// PDF layout — use # inside content blocks (otherwise Typst prints source as text)
#set page(paper: "us-letter", margin: 0.4in)
#set text(size: 9.25pt, lang: "en")
#set par(leading: 0.9em, spacing: 0.65em, justify: false)
#set block(spacing: 0.65em)

#let hdr-bg = rgb("#1e4d7b")
#let hdr-fg = white
#let row-even = rgb("#f4f7fa")
#let row-odd = white
#let border = rgb("#b8c5d4")

#let table-col-count(cols) = if type(cols) == int { cols } else { cols.len() }

#let table-cols-already-stretched(cols) = (
  type(cols) == array and cols.len() > 0 and cols.at(0) == 1fr
)

#let stretch-table(it) = table(
  columns: (1fr,) * table-col-count(it.columns),
  ..it.children,
)

#set table(
  inset: (x: 8pt, y: 5pt),
  stroke: (_, y) => (
    top: if y >= 1 { 0.4pt + border } else { 0pt },
    left: 0pt,
    right: 0pt,
    bottom: 0pt,
  ),
  fill: (x, y) => if y == 0 { hdr-bg } else if calc.even(y) { row-even } else { row-odd },
)

// Stretch every pandoc table to full text width (int cols and %-width cols).
#show table: it => {
  if table-cols-already-stretched(it.columns) {
    it
  } else {
    stretch-table(it)
  }
}

// Pandoc wraps tables in centered figures — use full width and drop centering.
#show figure.where(kind: table): fig => {
  block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
    #box(width: 100%, clip: true, radius: 4pt, stroke: 0.85pt + border.darken(8%))[
      #block(width: 100%)[
        #show align: it => block(width: 100%)[#it.body]
        #fig.body
      ]
    ]
  ]
}

#show table.cell.where(y: 0): it => {
  set text(fill: hdr-fg, weight: "bold", size: 9.25pt)
  it
}

#show heading.where(level: 1): it => {
  block(below: 0.5em)[
    #set text(size: 12.5pt, weight: "bold")
    #it
  ]
}

#show heading.where(level: 2): it => {
  block(above: 0.7em, below: 0.4em)[
    #set text(size: 10.25pt, weight: "bold")
    #it
  ]
}

#show math.equation: it => {
  block(width: 100%, above: 0.35em, below: 0.35em)[
    #align(center)[#it]
  ]
}

#show list: it => {
  block(above: 0.25em, below: 0.25em)[#it]
}

#show list.item: it => {
  block(above: 0.08em, below: 0.08em)[#it]
}
