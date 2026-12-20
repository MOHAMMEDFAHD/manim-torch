# deepmanim.org

The website of manim-torch: the film gallery, the three galleries (Foundations,
Machine Learning, Deep Learning), the encyclopedia of 196 concepts, the labs and
the documentation. It is built from this repository, so it never needs editing by hand.

## How it stays up to date

`.github/workflows/site.yml` runs on every push to `main` that changes `gallery/`,
`docs/`, `notebooks/`, `src/`, `site/`, `CHANGELOG.md`, `CONTRIBUTING.md` or
`pyproject.toml`, in two jobs:

1. **Build** (no secrets): installs the tools, runs `python site/build.py`, and keeps
   the result as the `deepmanim-site` artifact for 7 days.
2. **Deploy** (in the `deepmanim-production` environment, which only `main` can use):
   installs nothing, uploads the built site over SSH, checks that the home page, the
   gallery, the sitemap and `llms.txt` answer, and tells IndexNow about the film pages.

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

## The video gallery (long-form films)

`/gallery/` lists the complete films of manim-torch, ML-manim and DL-manim, each with
its own page at `/gallery/<id>`. The video files are **not** in this repository and
are **not** uploaded by the deploy: they are hosted on AWS (or any https host) and
`site/videos.json` only points to them. That keeps the repository and every deploy small.

The quickest way to list rendered films is the helper script. Point it at a folder
laid out the way `scripts/build_web.py` writes it (`<film_file>/video.mp4` and
`captions.vtt` in each sub-folder):

```bash
python scripts/add_long_videos.py C:/Users/me/Documents/deepmanim-videos \
    --base-url https://d1234abcd.cloudfront.net/
```

For every film it reads the length from the `.mp4` file (no ffmpeg needed), copies the
captions to `site/videos/<id>.vtt` and adds or updates the entry in `site/videos.json`.
It does not upload anything: upload the videos as `<package>/<id>.mp4` under the
base address, where `<id>` is the folder name with `_` turned into `-`
(`t04_strides` gives `t04-strides.mp4`). Run it again after re-rendering: existing
entries keep their date, title and summary.

The file it writes looks like this, and can also be edited by hand:

```json
{
  "base_url": "https://d1234abcd.cloudfront.net/",
  "videos": [
    {
      "id": "t04-strides",
      "package": "manim-torch",
      "published": "2026-12-20",
      "film": "T.04",
      "src": "manim-torch/t04-strides.mp4",
      "duration": 372,
      "captions": "t04-strides.vtt"
    }
  ]
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `base_url` | if any `src` is a path | The https address the videos are served from, ending in `/` (CloudFront, or later `https://videos.deepmanim.org/`). Changing it moves every video at once. |
| `id` | yes | The page address, `/gallery/<id>`: lowercase words joined by `-`. Never change it once published. |
| `package` | yes | `manim-torch`, `ml-manim` or `dl-manim` |
| `src` | yes | A path below `base_url` (`manim-torch/t04-strides.mp4`) or a full https address of the `.mp4` (H.264, `-movflags +faststart`) or `.webm` |
| `duration` | yes | Length in whole seconds |
| `published` | yes | `YYYY-MM-DD` |
| `film` | no | The concept id of the short film it completes (for example `T.04`). Links the two pages and reuses the film's poster, preview, title and summary. |
| `title`, `summary` | if no `film` | Shown on the card and the page, and used by search engines. Set them to override the film's own. |
| `poster` | if no `film` | A file name in `site/videos/` or an https address |
| `captions` | no, but recommended | A `.vtt` file name in `site/videos/` (best: no CORS needed) or an https address |
| `width`, `height` | no | Default 1920 x 1080 |

The build checks every entry and stops with a clear message if something is wrong,
so a broken entry never goes live. Each video page gets `VideoObject` structured data,
Open Graph video tags, a video sitemap entry, a line in `llms.txt` and an IndexNow ping.
A film page whose concept has a long video shows a "Watch the full film" button.

### AWS setup (once)

1. A private S3 bucket (Block Public Access on). The current setup uses the folder
   `deepmanim/` in the `programmingoceanacademy` bucket (ap-southeast-1), with one
   sub-folder per package: `deepmanim/manim-torch/`, later `ml-manim/` and `dl-manim/`.
2. A CloudFront distribution in front of it with **origin path `/deepmanim`**, so it
   can reach nothing else in the bucket, Origin Access Control, HTTPS only,
   and optionally a custom domain such as `videos.deepmanim.org` (certificate in ACM,
   us-east-1, and a CNAME at the DNS host).
3. Upload each video with `Content-Type: video/mp4` and a long cache, for example
   `aws s3 cp t04-strides.mp4 s3://programmingoceanacademy/deepmanim/manim-torch/ --content-type video/mp4 --cache-control "public, max-age=31536000, immutable"`.
   Give a changed video a new file name instead of overwriting it.
4. Only if captions are hosted on AWS too: add a CORS rule on the bucket allowing
   `GET` from `https://deepmanim.org`, and forward the `Origin` header in CloudFront.
   Captions committed to `site/videos/` need none of this.
5. Set an AWS budget alert. Video traffic is the cost to watch.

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

## Security

The web host also serves other sites, so the deploy is built to give away as little as
possible even if a secret leaked.

| Layer | What it does |
| --- | --- |
| Locked key | On the server the deploy key is tied to `site/server/deepmanim-deploy.sh` (`command="...",restrict` in `~/.ssh/authorized_keys`). It can only upload a new copy of deepmanim.org: no shell, no other command, no tunnels, no access to other sites. |
| Upload checks | The script unpacks into a private folder first and refuses links, special files, names with `..` and uploads over 400 MB. |
| Static files only | PHP and CGI on the host run as the account that owns every site, so the script publishes only static file types (HTML, CSS, JS, images, fonts, video, ...). It refuses `.php` and other script files (also hidden in names like `x.php.png`), `.user.ini`, any `.htaccess` below the top folder, and a top `.htaccess` that adds handlers, CGI or PHP settings. After changing the script, run `install-deploy-lock.sh` again on the server. |
| Separate jobs | Packages from PyPI only run in the Build job, which has no secrets. |
| Protected environment | The secrets live in the `deepmanim-production` environment, limited to `main`, so a workflow on another branch cannot read them. Forks and Dependabot never get them. |
| Pinned server | `DEPLOY_KNOWN_HOSTS` holds the server's fingerprint, so the upload refuses an impostor server. |
| Pinned actions | Every action is pinned to a full commit SHA. |

If the key may have leaked, remove it on the server at once (your own login is unaffected):

```bash
sed -i '/github-deploy-deepmanim/d' ~/.ssh/authorized_keys
```

then make a new key and repeat the setup below.

## Setting up the deploy (once)

1. Make a key just for deploying (no passphrase):

   ```powershell
   ssh-keygen -t ed25519 -C "github-deploy-deepmanim" -f "$env:USERPROFILE\.ssh\deepmanim_deploy"
   ```

2. Add its public half to the server, then lock it with the two scripts in `site/server/`:

   ```bash
   cat deepmanim_deploy.pub >> ~/.ssh/authorized_keys
   bash install-deploy-lock.sh      # run on the server, next to deepmanim-deploy.sh
   ```

3. Settings > Environments > New environment `deepmanim-production`, with deployment
   branches limited to `main`, and these environment secrets:

   | Name | Value |
   | --- | --- |
   | `DEPLOY_SSH_KEY` | the private key (`deepmanim_deploy`, not `.pub`) |
   | `DEPLOY_KNOWN_HOSTS` | the output of `ssh-keyscan -p PORT HOST` |
   | `DEPLOY_HOST` | the server address |
   | `DEPLOY_PORT` | the SSH port |
   | `DEPLOY_USER` | the SSH user name |

4. Delete the private key from your computer; GitHub keeps the only copy.
5. Actions > Website > Run workflow. The Deploy job ends with `Deployed N pages`.

## Changing the design

Colours, type and components are in `static/assets/css/deepmanim.css`; page layouts in
`static/assets/css/site.css`. Browsers fetch the new files straight away: the pages
link them with a version taken from their contents.
