#!/bin/bash
# No root: fetch the 7 missing Chromium shared libs as .deb, unpack to ~/chromium-libs.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J chromium-libs
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
D=$HOME/chromium-libs; mkdir -p $D/debs; cd $D/debs
PKGS="libasound2t64 libatk1.0-0t64 libatk-bridge2.0-0t64 libatspi2.0-0t64 libcairo2 libcups2t64 libdbus-1-3 libdrm2 libgbm1 libnspr4 libnss3 libpango-1.0-0 libxcomposite1 libxdamage1 libxfixes3 libxkbcommon0 libxrandr2 libxext6 libx11-6 libxcb1 libxrender1 libxi6"
NEED=""; for p in $PKGS; do dpkg -s $p >/dev/null 2>&1 || NEED="$NEED $p"; done
echo "missing pkgs:$NEED"
apt-get download $NEED 2>&1 | tail -8
for f in *.deb; do dpkg -x "$f" $D; done
ls $D/usr/lib/x86_64-linux-gnu | head -20
export LD_LIBRARY_PATH=$D/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
ldd $HOME/pw-browsers/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell | grep "not found" || echo "ALL LIBS RESOLVED"
export PLAYWRIGHT_BROWSERS_PATH=$HOME/pw-browsers UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen >/dev/null || exit 1
uv run python - <<'PY'
import asyncio
from crawl4ai import AsyncWebCrawler
async def main():
    async with AsyncWebCrawler() as c:
        r = await c.arun("https://en.wikipedia.org/wiki/Warsaw_University_of_Technology")
        print("OK", r.success, len(r.markdown or ""), "chars")
asyncio.run(main())
PY
echo rc=$?
