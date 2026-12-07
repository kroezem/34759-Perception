# Exam handbook website

Open **`../OPEN-HANDBOOK.html`** (or `out/index.html`) in a browser. Works offline from `file://`.

## Rebuild after editing

```sh
cd Exam-Handbook/Site
../.venv/bin/python diagrams/registration.py   # only if a diagram script changed
../.venv/bin/python tools/test_recipes.py      # runs every recipe; must all say ok
../.venv/bin/python build.py                   # fails on undefined [[terms]] or broken links
```

## Writing content (`content/*.md`)

Front matter: `title`, `nav_title`, `section` (Start here / Topics / Exam tools / Practice), `order`, `summary`, `keywords`.

| Syntax | Result |
|---|---|
| `![caption](slide:w05/22)` | slide 22 of the Week 5 deck (prefix match on `images/slides/<deck>`; `slide:w04-epi/12` to pick a deck) |
| `![caption](diagram:file.png)` / `![caption](web:file.png)` | generated diagram / downloaded image (credit the source in the caption) |
| `::: term Name \| alias \| alias` … `:::` | glossary definition (collected into the Glossary page and hover tooltips) |
| `[[term]]`, `[[term\|shown text]]` | link to a term with hover definition |
| `::: def` `trap` `exam` `tip` `why` `vars` `steps` `answer` `read` (optional custom title after the name) | call-out boxes |
| `@@recipe file.py` | embed a tested recipe from `recipes/` |
| `$…$`, `$$…$$` | KaTeX maths. Inside tables write `\Vert` instead of `\|`. |
