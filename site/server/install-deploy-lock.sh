#!/bin/bash
# Run once on the web host, from the folder that holds both scripts:
#     bash install-deploy-lock.sh
#
# 1. installs deepmanim-deploy.sh as ~/bin/deepmanim-deploy.sh
# 2. finds the key whose comment is "github-deploy-deepmanim" in
#    ~/.ssh/authorized_keys and rewrites only that line to
#        command="~/bin/deepmanim-deploy.sh",restrict ssh-ed25519 AAAA... github-deploy-deepmanim
#    so that key can do nothing except deploy deepmanim.org.
# Every other key (your own login) is left exactly as it was, and a dated
# backup of authorized_keys is kept next to it. Running it again is safe.
set -euo pipefail

COMMENT="github-deploy-deepmanim"
HERE="$(cd "$(dirname "$0")" && pwd)"
AK="$HOME/.ssh/authorized_keys"
DEPLOY="$HOME/bin/deepmanim-deploy.sh"

[ -f "$HERE/deepmanim-deploy.sh" ] || { echo "deepmanim-deploy.sh must be next to this script" >&2; exit 1; }
[ -f "$AK" ] || { echo "no $AK" >&2; exit 1; }

count=$(grep -c "$COMMENT" "$AK" || true)
if [ "$count" != 1 ]; then
  echo "expected exactly one key named $COMMENT in $AK, found $count; nothing changed" >&2
  exit 1
fi

mkdir -p "$HOME/bin"
install -m 700 "$HERE/deepmanim-deploy.sh" "$DEPLOY"

backup="$AK.bak-$(date +%Y%m%d-%H%M%S)"
cp -p "$AK" "$backup"

key=$(grep "$COMMENT" "$AK" | grep -oE '(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp[0-9]+) [A-Za-z0-9+/=]+')
tmp="$AK.tmp.$$"
grep -v "$COMMENT" "$AK" > "$tmp" || true
printf 'command="%s",restrict %s %s\n' "$DEPLOY" "$key" "$COMMENT" >> "$tmp"
chmod 600 "$tmp"
mv "$tmp" "$AK"

echo "Done. The key '$COMMENT' can now only run $DEPLOY."
echo "Other keys in authorized_keys: $(grep -vc "$COMMENT" "$AK" || true) (unchanged)."
echo "Backup: $backup"
