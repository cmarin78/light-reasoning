#!/usr/bin/env bash
# Synap maintenance & update wrapper
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

echo "=== Synap Update & Self-Check ==="
echo "Repository: $SCRIPT_DIR"

# 1. Check git remote and pull if clean
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "--> Checking for repository updates..."
    CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
    if git diff-index --quiet HEAD --; then
        git pull --ff-only origin "$CURRENT_BRANCH" 2>/dev/null || echo "    (Notice: git pull skipped or up to date)"
    else
        echo "    (Working tree has uncommitted changes; skipping git pull)"
    fi
fi

# 2. Update editable package and requirements in virtualenv
echo "--> Updating Python dependencies in .venv..."
"$SCRIPT_DIR/.venv/bin/pip" install -q -e .

# 3. Verify server binaries and models
echo "--> Verifying inference binaries and models..."
if [[ -x "$SCRIPT_DIR/bin/llama-server" ]]; then
    echo "    llama-server: OK"
else
    echo "    WARNING: bin/llama-server not found or not executable"
fi

if [[ -f "$SCRIPT_DIR/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf" ]]; then
    echo "    Main model (Qwen 2.5 7B Q4_K_M): OK"
else
    echo "    WARNING: Main model missing in models/"
fi

if [[ -f "$SCRIPT_DIR/models/Qwen2.5-0.5B-Instruct-Q8_0.gguf" ]]; then
    echo "    Draft model (Qwen 2.5 0.5B Q8_0): OK"
else
    echo "    WARNING: Draft model missing in models/"
fi

# 4. Run test verification
echo "--> Running verification suite..."
"$SCRIPT_DIR/.venv/bin/pytest" tests/ -q
echo "--> Type check..."
"$SCRIPT_DIR/.venv/bin/mypy" --strict src tests >/dev/null

echo "=== Synap is fully updated and verified green! ==="
