# vlrmzz.github.io

Personal site of Vlr Mzz: [vlrmzz.github.io](https://vlrmzz.github.io).

Plain static HTML, CSS, and JavaScript served directly by GitHub Pages (`.nojekyll`, no build step).

## Structure

- `index.html` — home page
- `work/` — case studies and research
- `projects/` — personal projects
- `writing/` — experiment write-ups (code in [ai-claims-experiments](https://github.com/vlrmzz/ai-claims-experiments))
- `about/` — background, education, grants, contact
- `archive/`, `2021/`, `2022/` — older data-science posts from 2021–22
- `404.html` — custom not-found page
- `assets/site.css`, `assets/site.js` — single stylesheet and script
- `img/` — post figures and `img/og/` link-preview cards
- `feed.xml`, `sitemap.xml`, `robots.txt` — Atom feed and search-engine files (maintained by hand when adding a post)

The `/radar/` menu entry points to a separate GitHub Pages repository under the same domain.

## Local preview

```sh
python3 -m http.server 4321
```
