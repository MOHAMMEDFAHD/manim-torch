#!/bin/bash
# The only command the GitHub deploy key can run on the web host.
#
# install-deploy-lock.sh ties the key to this script in ~/.ssh/authorized_keys
# (command="...",restrict), so whatever command a client asks for, this runs
# instead. It reads a .tar.gz of the built site from stdin, checks it, and copies
# it into deepmanim.org's public_html. It cannot read, list or change anything else.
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
[ -d "$TARGET" ] || { echo "refused: $TARGET does not exist" >&2; exit 1; }

cp -R "$STAGE"/. "$TARGET"/
find "$TARGET" -type d -exec chmod 755 {} +
find "$TARGET" -type f -exec chmod 644 {} +
echo "Deployed $(find "$STAGE" -name '*.html' | wc -l) pages to deepmanim.org"
