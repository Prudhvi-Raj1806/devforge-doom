#!/bin/sh
# Download the friend's public Drive folder at 04:57 (or now with "now"), unzip all parts into checkpoints/remote/friend/.
cd "$(dirname "$0")/.."
URL=https://drive.google.com/drive/folders/1IQJQ9Vv4ctm04wwCiSoCKj1yrnUpGCRD
[ "$1" = now ] || while [ "$(date +%H%M)" -lt 0457 ] || [ "$(date +%H)" -gt 12 ]; do sleep 30; done
D=checkpoints/remote/friend_dl; mkdir -p $D checkpoints/remote/friend
for try in 1 2 3; do ../aws-venv/bin/gdown --folder "$URL" -O $D -q && break; sleep 30; done
for z in $(find $D -name "*.zip"); do unzip -o -q "$z" -d checkpoints/remote/friend/; done
find $D -name "*.pt" -exec cp {} checkpoints/remote/friend/ \; ; find $D -name "*.md" -exec cp {} checkpoints/remote/friend/ \;
# flatten any subfolders from the zips
find checkpoints/remote/friend -mindepth 2 -name "*.pt" -exec mv {} checkpoints/remote/friend/ \;
echo "friend files: $(ls checkpoints/remote/friend/*.pt 2>/dev/null | wc -l) .pt"; ls checkpoints/remote/friend | head -40
echo FETCH_DONE
