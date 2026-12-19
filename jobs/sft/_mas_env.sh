# Sourced after _common.sh by jobs that run the mas-deepr system (evals):
# project venv on node-local disk, mas-deepr checkout at the locked rev (for
# scripts/run_mcp_server.py), and start_mcp (MCP tool server on a free port).
# Same steps as generate.sbatch, so eval and generation use one environment.
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
(cd "$REPO" && uv sync --frozen) || exit 1
LOCKED_REV=$(grep -m1 -o 'kapitan05/mas-deepr.git[^"]*#[0-9a-f]\{40\}' "$REPO/uv.lock" | sed 's/.*#//')
MAS_DEEPR_REV=${MAS_DEEPR_REV:-${LOCKED_REV:-main}}
[ -d "$HOME/mas-deepr" ] || git clone https://github.com/kapitan05/mas-deepr.git "$HOME/mas-deepr"
(cd "$HOME/mas-deepr" && git fetch -q && git checkout -q "$MAS_DEEPR_REV") || exit 1
echo "mas-deepr rev $MAS_DEEPR_REV"

start_mcp() {  # start_mcp LOGFILE -> sets MCP_URL, appends the pid to PIDS
  local port; port=$(free_port)
  (cd "$HOME/mas-deepr" && exec uv run --project "$REPO" python \
     scripts/run_mcp_server.py --transport http --host 127.0.0.1 --port "$port") \
     > "$1" 2>&1 &
  PIDS+=($!)
  sleep 20; kill -0 "${PIDS[-1]}" || { echo "MCP server died"; tail -30 "$1"; return 1; }
  MCP_URL="http://127.0.0.1:$port/mcp"
}
