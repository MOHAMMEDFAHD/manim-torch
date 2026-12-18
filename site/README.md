# deepmanim.org

The website of manim-torch: the film gallery, the three galleries (Foundations,
Machine Learning, Deep Learning), the encyclopedia of 196 concepts, the labs and
the documentation. It is built from this repository, so it never needs editing by hand.

## How it stays up to date

`.github/workflows/site.yml` runs on every push to `main` that changes `gallery/`,
`docs/`, `notebooks/`, `site/`, `CHANGELOG.md` or `pyproject.toml`. It:

1. builds the site with `python site/build.py`,
2. keeps the result as the `deepmanim-site` artifact for 7 days,
3. uploads it to the web host over SSH,
4. checks that the home page, the gallery, the sitemap and `llms.txt` answer,
5. tells Bing, Yandex and other IndexNow search engines about the film pages.

You can also run it by hand: Actions > Website > Run workflow.

## Where each part comes from

| On the site | Read from |
| --- | --- |
| The films, their titles and summaries | `gallery/_films.py` and `docs/gallery.md` |
| Posters and animated previews | `docs/_static/gallery/<film>.png` and `.gif` |
| Source and notebook links | `gallery/<film>.py` and `notebooks/<film>.ipynb` |
| Version, release date, "since" labels, the "New in the library" row | `CHANGELOG.md` |
| Getting started, film standard, adding a film, trace files, decisions, changelog, contributing | `docs/*.md`, `CHANGELOG.md`, `CONTRIBUTING.md` |
| API reference | the docstrings in `src/manim_torch` (read without importing) |
| The 196 encyclopedia pages, labs, curriculum, about | `site/encyclopedia/` |
| Styles, scripts, logos, KaTeX | `site/static/` |

A new film therefore appears on the website, in its gallery, on its own page, inside
its encyclopedia entry, in the sitemap, the feed and `llms.txt` as soon as its pull
request is merged, as long as it follows `docs/adding_a_film.md` (its section in
`docs/gallery.md`, its `FilmEntry`, its poster and preview, and a changelog line).

## Build it yourself

```bash
pip install markdown pygments pillow
sudo apt-get install librsvg2-bin      # rsvg-convert, for the share images
python site/build.py                   # writes site/_build/public_html
python -m http.server -d site/_build/public_html
```

Clean addresses such as `/manim-torch/t04-strides` need the `.htaccess` rules, so
locally open the `.html` files directly (for example `/manim-torch/t04-strides.html`).

## Files

| File | What it does |
| --- | --- |
| `build.py` | Runs the steps below into `site/_build/` |
| `make_catalogue.py` | Joins the 196 concepts with the released films into `catalogue.json` |
| `make_og.py` | Draws a 1200 x 630 share image for every page (`fonts/` holds its fonts) |
| `build_site.py` | Writes every page, the sitemap, robots.txt, llms.txt, the feed and `.htaccess` |
| `changelog.py` | Reads versions, dates and the order of new films from `CHANGELOG.md` |
| `encyclopedia/` | The encyclopedia pages the generator wraps in the site layout |
| `static/` | Copied into the site as it is |

## Setting up the deploy (once)

1. Make a key pair just for deploying (Windows PowerShell; press Enter twice for no passphrase):

   ```powershell
   ssh-keygen -t ed25519 -C "github-deploy-deepmanim" -f "$env:USERPROFILE\.ssh\deepmanim_deploy"
   ```

2. Allow that key on the web host (you type your hosting password once):

   ```powershell
   type "$env:USERPROFILE\.ssh\deepmanim_deploy.pub" | ssh -p PORT USER@HOST "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
   ```

3. In GitHub, Settings > Secrets and variables > Actions > New repository secret, add:

   | Name | Value |
   | --- | --- |
   | `DEPLOY_SSH_KEY` | the whole content of `deepmanim_deploy` (the private key, not `.pub`) |
   | `DEPLOY_HOST` | the server address |
   | `DEPLOY_PORT` | the SSH port |
   | `DEPLOY_USER` | the SSH user name |
   | `DEPLOY_PATH` | the absolute path of the site's `public_html` |

4. Actions > Website > Run workflow. The log ends with the deployed page count and
   `200` for each checked address.

## Changing the design

Colours, type and components are in `static/assets/css/deepmanim.css`; page layouts in
`static/assets/css/site.css`. Browsers fetch the new files straight away: the pages
link them with a version taken from their contents.
