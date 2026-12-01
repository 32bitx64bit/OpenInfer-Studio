-- MCP server registry and chat tool-call message columns.
-- Secrets for MCP env vars and HTTP headers are stored in the OS keychain,
-- never in plaintext in SQLite.

CREATE TABLE IF NOT EXISTS mcp_servers (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    transport    TEXT NOT NULL DEFAULT 'stdio', -- stdio|http
    command      TEXT NOT NULL DEFAULT '',
    args_json    TEXT NOT NULL DEFAULT '[]',
    cwd          TEXT NOT NULL DEFAULT '',
    url          TEXT NOT NULL DEFAULT '',
    env_json     TEXT NOT NULL DEFAULT '{}',
    headers_json TEXT NOT NULL DEFAULT '{}',
    enabled      INTEGER NOT NULL DEFAULT 1,
    auto_approve INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

ALTER TABLE conversation_messages ADD COLUMN tool_calls_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE conversation_messages ADD COLUMN tool_call_id    TEXT NOT NULL DEFAULT '';
ALTER TABLE conversation_messages ADD COLUMN tool_name       TEXT NOT NULL DEFAULT '';
