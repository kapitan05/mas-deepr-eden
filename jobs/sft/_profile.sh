# Sourced by generate.sbatch, train_lib.sh, eval_lib.sh to load a ModelProfile
# (configs/profiles/<name>.yaml) into PROFILE_* variables without requiring
# pydantic/pyyaml on bare compute-node system python3.
#
# Usage:
#   . "$SRC/jobs/sft/_profile.sh"
#   load_profile_vars "${MODEL_PROFILE:-${TASK_PROFILE:-}}" || exit 1
#
# No-op (returns 0) when the profile name is empty, keeping legacy 4B defaults.

load_profile_vars() {
  local name=${1:-}
  [ -n "$name" ] || return 0
  local root=${SRC:-${REPO:-.}}
  local py=${PYP:-${PY:-python3}}
  local out
  if out=$(PYTHONPATH=$root/src "$py" -m mas_deepr_eden.profiles \
      --profiles-dir "$root/configs/profiles" env "$name" 2>/dev/null); then
    eval "$out"
    return 0
  fi
  # Stdlib-only fallback when running before a venv is created (flat YAML).
  out=$(python3 - "$root/configs/profiles" "$name" <<'PY'
import pathlib, shlex, sys
pdir, name = pathlib.Path(sys.argv[1]), sys.argv[2]
path = pathlib.Path(name)
if not path.is_file():
    path = pdir / f"{name}.yaml"
if not path.is_file():
    sys.stderr.write(f"unknown model profile {name!r} in {pdir}\n")
    sys.exit(1)
raw = {}
for line in path.read_text(encoding="utf-8").splitlines():
    line = line.split("#", 1)[0].strip()
    if not line or ":" not in line:
        continue
    k, v = (part.strip() for part in line.split(":", 1))
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        v = v[1:-1]
    raw[k] = "" if v in ("null", "~") else v
def b(key, default="false"):
    return raw.get(key, default).lower() in ("true", "1", "yes")
thinking = b("thinking")
disable_req = b("disable_thinking_in_request")
model_id = raw.get("model_id", "")
env = {
    "PROFILE_NAME": raw.get("name", path.stem),
    "PROFILE_MODEL_ID": model_id,
    "PROFILE_TOKENIZER": raw.get("tokenizer_id") or model_id,
    "PROFILE_FAMILY": raw.get("family", "qwen3"),
    "PROFILE_THINKING": "1" if thinking else "0",
    "PROFILE_THINKING_BOOL": "true" if thinking else "false",
    "PROFILE_LF_TEMPLATE": raw.get("lf_template", "qwen3_nothink"),
    "PROFILE_TOOL_PARSER": raw.get("tool_call_parser", "hermes"),
    "PROFILE_REASONING_PARSER": raw.get("reasoning_parser", ""),
    "PROFILE_DISABLE_THINKING_IN_REQUEST": "1" if disable_req else "0",
    "PROFILE_DISABLE_THINKING_BOOL": "true" if disable_req else "false",
    "PROFILE_CHAT_TEMPLATE": raw.get("chat_template", ""),
    "PROFILE_TP": raw.get("tp", "1"),
    "PROFILE_MAX_MODEL_LEN": raw.get("max_model_len", "32768"),
    "PROFILE_CUTOFF_LEN": raw.get("cutoff_len", "16384"),
    "PROFILE_MAX_COMPLETION_LEN": raw.get("max_completion_len", "4096"),
    "PROFILE_TEMPERATURE": raw.get("temperature", "0.7"),
    "PROFILE_TOP_P": raw.get("top_p", ""),
    "PROFILE_TOP_K": raw.get("top_k", ""),
    "PROFILE_MIN_P": raw.get("min_p", ""),
    "PROFILE_PRESENCE_PENALTY": raw.get("presence_penalty", ""),
    "PROFILE_FINAL_TURN_KEEPS_TOOLS": "true" if b("final_turn_keeps_tools", "true") else "false",
    "PROFILE_SUPPORTS_CODE_EXEC": "true" if b("supports_code_exec", "false") else "false",
    "PROFILE_MEMORY": raw.get("memory", "folding"),
    "PROFILE_SFT_CONFIG": raw.get("sft_config", ""),
    "PROFILE_GPU_MEM_UTIL": raw.get("gpu_memory_utilization", "0.85"),
}
for k, v in env.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
  ) || return 1
  eval "$out"
}
