#!/usr/bin/env bash
# Minimal cannbot-compatible installer for the MetaXWiki knowledge skill.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLIENT="${1:-}"
PROJECT="${2:-}"
MODE="${3:-consumer}"
shift $(( $# >= 3 ? 3 : $# )) || true
PLATFORM=""
WITH_MCP=0
KNOWLEDGE_ROOT="$ROOT"

usage() {
  cat <<'EOF'
Usage: bash install.sh <claude|codex|cursor|opencode|trae|copilot> <project-path> [consumer|contributor] [options]

Options:
  --knowledge-root <path>  MetaXWiki checkout (default: this repository)
  --platform <c500|c550|c600u>  Write the project default platform
  --with-mcp               Write .mcp.json for the read-only MCP server
EOF
}

[[ -n "$CLIENT" && -n "$PROJECT" ]] || { usage; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --knowledge-root) KNOWLEDGE_ROOT="$2"; shift 2 ;;
    --platform) PLATFORM="$2"; shift 2 ;;
    --with-mcp) WITH_MCP=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[[ -d "$KNOWLEDGE_ROOT/knowledge" ]] || { echo "invalid knowledge root: $KNOWLEDGE_ROOT" >&2; exit 2; }
mkdir -p "$PROJECT"

ENV_DIR="$PROJECT/.metaxwiki"
mkdir -p "$ENV_DIR"
{
  echo "export METAXWIKI_KNOWLEDGE_ROOT=$KNOWLEDGE_ROOT"
  [[ -n "$PLATFORM" ]] && echo "export METAXWIKI_KNOWLEDGE_PLATFORM=$PLATFORM"
} > "$ENV_DIR/knowledge.env"

mkdir -p "$PROJECT/.agents/skills"
ln -sfn "$KNOWLEDGE_ROOT" "$PROJECT/.agents/skills/metaxwiki"

if [[ "$WITH_MCP" -eq 1 ]]; then
  cat > "$PROJECT/.mcp.json" <<EOF
{
  "mcpServers": {
    "metaxwiki-knowledge": {
      "command": "python3",
      "args": ["$KNOWLEDGE_ROOT/mcp-server/server.py", "--knowledge-root", "$KNOWLEDGE_ROOT"]
    }
  }
}
EOF
fi

echo "Installed MetaXWiki ($MODE) for $CLIENT at $PROJECT"
echo "  knowledge root: $KNOWLEDGE_ROOT"
echo "  env: $ENV_DIR/knowledge.env"
[[ -n "$PLATFORM" ]] && echo "  default platform: $PLATFORM"
[[ "$WITH_MCP" -eq 1 ]] && echo "  MCP: $PROJECT/.mcp.json"
