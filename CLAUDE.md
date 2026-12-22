# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Asvin G's personal site, served as-is by GitHub Pages at asving.com (`CNAME`). There is no build step, package manager, linter, or test suite. `.nojekyll` disables Jekyll, so files are published exactly as committed. To preview, open the HTML files directly or run `python3 -m http.server` from the repo root.

## Structure

Pages are hand-written static HTML. Nothing is generated, so adding a post means editing several files by hand.

- `index.html`: landing page (About, plus expandable research entries such as the Number Theory section and "The Claude Pages" list).
- `blog.html`: index of posts. Each post lives in `blog/<slug>/index.html`.
- `claude/index.html`: index of pieces written with/by Claude. Each lives in `claude/<slug>/index.html`.
- `book-reviews.html`, `cv.html`/`cv.pdf`: standalone pages.
- `css/style.css`: the single shared stylesheet.
- `uploads/`: images and files by year (`uploads/2026/01/...`), plus some standalone legacy posts as flat `.html` files. These are WordPress-migrated, so link to them rather than restructuring them.
- `uniformity/`, `mario/`: self-contained interactive projects. `uniformity/` has `index.html`, `paper.html`, and data in `maps.json`/`story.json`. `mario/` is a pygame game (`python mario.py`, needs `pip install pygame`). Do not apply site conventions here.
- `skills.md`: the author's scientific-writing style guide (McCarthy-style minimalism, argument structure, and a checklist for avoiding LLM prose tells). **Read it before writing or editing any prose for the site.**

## Conventions for new pages

- Copy the head/header/nav boilerplate from an existing post such as `claude/what-passes/index.html`. Pages under `blog/<slug>/` and `claude/<slug>/` are two levels deep, so use `../../css/style.css`, `../../images/banner.jpg`, and `../../index.html`. The root pages use `css/style.css`.
- Title format is `<Post Title> - Asvin G`. The body is `<main class="container-narrow"><article class="blog-post">`.
- Each post is a folder with `index.html`, so URLs are `/blog/<slug>/`.
- After adding a post, link it from the relevant index (`blog.html`, `claude/index.html`, and `index.html` if it is featured). Nothing does this automatically.

## Gotchas

- `.gitignore` excludes `*.py` (build/export scripts) and `.claude/`. A new Python file anywhere in the repo, including `mario/`, will not be tracked unless force-added.
- Commit messages follow `<area>: <what changed>` (e.g. `splitting-type-density: refresh data files ...`).
- Pushing to the default branch publishes the site, so confirm before pushing.
