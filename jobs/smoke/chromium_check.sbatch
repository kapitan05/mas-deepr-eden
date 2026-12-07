#!/bin/bash
# CPU: can crawl4ai's Chromium run on a compute node (no root)? fetch_page needs it.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J chromium-check
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export PLAYWRIGHT_BROWSERS_PATH=$HOME/pw-browsers
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen >/dev/null || exit 1
uv run python -m playwright install chromium 2>&1 | tail -3
echo "== launch"
uv run python - <<'PY'
import asyncio
from crawl4ai import AsyncWebCrawler
async def main():
    async with AsyncWebCrawler() as c:
        r = await c.arun("https://en.wikipedia.org/wiki/Warsaw_University_of_Technology")
        print("OK", r.success, len((r.markdown or "")), "chars")
asyncio.run(main())
PY
echo "rc=$?"; du -sh $PLAYWRIGHT_BROWSERS_PATH
