#!/bin/bash
# The only command the GitHub deploy key can run on the web host.
#
# install-deploy-lock.sh ties the key to this script in ~/.ssh/authorized_keys
# (command="...",restrict), so whatever command a client asks for, this runs
# instead. It reads a .tar.gz of the built site from stdin, checks it, and copies
# it into deepmanim.org's public_html. It cannot read, list or change anything else,
# and it publishes only static files, never code the web server would run.
set -euo pipefail
umask 022

TARGET="$HOME/domains/deepmanim.org/public_html"
STAGE="$HOME/.deepmanim-stage"
MAX_BYTES=$((400 * 1024 * 1024))   # refuse anything larger than 400 MB

rm -rf "$STAGE"
mkdir -p "$STAGE"
trap 'rm -rf "$STAGE"' EXIT

# Unpack into a private staging folder first. GNU tar drops leading "/" and
# refuses names containing "..", so nothing can land outside the stage.
head -c "$MAX_BYTES" | tar -xzf - -C "$STAGE" --no-same-owner --no-same-permissions

# Only plain files and folders are allowed: a symbolic link could point at
# another site's files, so any link or special file stops the deploy.
if [ -n "$(find "$STAGE" ! -type f ! -type d -print -quit)" ]; then
  echo "refused: the upload contains links or special files" >&2
  exit 1
fi
[ -f "$STAGE/index.html" ] || { echo "refused: no index.html in the upload" >&2; exit 1; }

# The web host runs PHP and CGI files as the same account that owns every other
# site on it, so one such file in deepmanim.org would reach them all. The site
# is static: only these kinds of files may be published.
ALLOWED='html|htm|css|js|mjs|map|json|xml|txt|md|webmanifest|ico|png|jpg|jpeg|gif|webp|avif|svg|woff|woff2|ttf|otf|mp4|webm|vtt|pdf'
bad="$(find "$STAGE" -type f ! -path "$STAGE/.htaccess" -print \
  | grep -viE "\.($ALLOWED)\$" | head -n 5 || true)"
# A name such as page.php.png can still run as PHP on some servers.
[ -n "$bad" ] || bad="$(find "$STAGE" -type f -print \
  | grep -iE '\.(php[0-9s]?|phtml|phar|pht|cgi|pl|py|sh|asp|aspx|jsp|shtml)(\.|$)' | head -n 5 || true)"
if [ -n "$bad" ]; then
  echo "refused: these files are not static web files:" >&2
  echo "${bad//$STAGE\//  }" >&2
  exit 1
fi
# The one .htaccess (at the top) may set redirects, headers and caching, but not
# turn any file into a program or change PHP settings.
if [ -f "$STAGE/.htaccess" ] && grep -qiE \
  'addhandler|sethandler|removehandler|^[[:space:]]*action[[:space:]]|php|execcgi|cgi-script|x-httpd|includes|scriptalias|\[[^]]*h=' \
  "$STAGE/.htaccess"; then
  echo "refused: .htaccess tries to run code or change PHP settings" >&2
  exit 1
fi
[ -d "$TARGET" ] || { echo "refused: $TARGET does not exist" >&2; exit 1; }

cp -R "$STAGE"/. "$TARGET"/
find "$TARGET" -type d -exec chmod 755 {} +
find "$TARGET" -type f -exec chmod 644 {} +
echo "Deployed $(find "$STAGE" -name '*.html' | wc -l) pages to deepmanim.org"
