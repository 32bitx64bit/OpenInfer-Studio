// Package mcp implements a Model Context Protocol (MCP) client and server
// manager supporting stdio (via internal/processes supervision) and Streamable
// HTTP / legacy SSE transports.
package mcp

import (
	"encoding/json"

	"github.com/openinfer/openinfer-studio/internal/auth"
)

const (
	// ProtocolVersion is the MCP protocol version advertised during initialize.
	ProtocolVersion = "2025-03-26"

	// keychainSentinel replaces secret values in SQLite so credentials never
	// touch the database or logs.
	keychainSentinel = "__KEYCHAIN__"
)

// EventSink publishes structured backend events to WebSocket clients.
type EventSink interface {
	Publish(event string, payload any)
}

// SecretStore abstracts OS credential vault operations so unit tests do not
// depend on a running D-Bus/Keychain daemon.
type SecretStore interface {
	Store(name, value string) error
	Load(name string) string
	Delete(name string) error
}

type osKeychain struct{}

func (osKeychain) Store(name, value string) error { return auth.StoreSecret(name, value) }
func (osKeychain) Load(name string) string        { return auth.LoadSecret(name) }
func (osKeychain) Delete(name string) error       { return auth.DeleteSecret(name) }

// ServerConfig is the stored configuration of one MCP server.
type ServerConfig struct {
	ID          string            `json:"id"`
	Name        string            `json:"name"`
	Transport   string            `json:"transport"` // "stdio" | "http"
	Command     string            `json:"command,omitempty"`
	Args        []string          `json:"args,omitempty"`
	Cwd         string            `json:"cwd,omitempty"`
	URL         string            `json:"url,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
	Headers     map[string]string `json:"headers,omitempty"`
	Enabled     bool              `json:"enabled"`
	AutoApprove bool              `json:"auto_approve"`
	CreatedAt   string            `json:"created_at"`
	UpdatedAt   string            `json:"updated_at"`
}

// ServerInput is the create/update payload accepted by the control API.
// Secret keys omitted or carrying keychainSentinel on update retain their
// existing OS keychain values.
type ServerInput struct {
	Name        string            `json:"name"`
	Transport   string            `json:"transport"`
	Command     string            `json:"command"`
	Args        []string          `json:"args"`
	Cwd         string            `json:"cwd"`
	URL         string            `json:"url"`
	Env         map[string]string `json:"env"`
	Headers     map[string]string `json:"headers"`
	Enabled     *bool             `json:"enabled"`
	AutoApprove *bool             `json:"auto_approve"`
}

// Implementation identifies an MCP client or server during initialize.
type Implementation struct {
	Name    string `json:"name"`
	Version string `json:"version,omitempty"`
}

// ToolInfo describes one tool exposed by an MCP server.
type ToolInfo struct {
	ServerID    string          `json:"server_id"`
	ServerName  string          `json:"server_name"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"input_schema"`
}

// ServerView is the safe, secret-redacted representation returned to the UI.
type ServerView struct {
	ID               string            `json:"id"`
	Name             string            `json:"name"`
	Transport        string            `json:"transport"`
	Command          string            `json:"command,omitempty"`
	Args             []string          `json:"args"`
	Cwd              string            `json:"cwd,omitempty"`
	URL              string            `json:"url,omitempty"`
	Env              map[string]string `json:"env"`
	SecretEnvKeys    []string          `json:"secret_env_keys"`
	Headers          map[string]string `json:"headers"`
	SecretHeaderKeys []string          `json:"secret_header_keys"`
	Enabled          bool              `json:"enabled"`
	AutoApprove      bool              `json:"auto_approve"`
	State            string            `json:"state"` // disconnected|connecting|connected|error
	Error            string            `json:"error,omitempty"`
	ProtocolVersion  string            `json:"protocol_version,omitempty"`
	ServerInfo       *Implementation   `json:"server_info,omitempty"`
	Tools            []ToolInfo        `json:"tools"`
	ToolCount        int               `json:"tool_count"`
	CreatedAt        string            `json:"created_at"`
	UpdatedAt        string            `json:"updated_at"`
}

// ContentBlock is one output block from MCP tools/call.
type ContentBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	MimeType string `json:"mimeType,omitempty"`
	Data     string `json:"data,omitempty"`
	Resource *struct {
		URI      string `json:"uri,omitempty"`
		MimeType string `json:"mimeType,omitempty"`
		Text     string `json:"text,omitempty"`
	} `json:"resource,omitempty"`
}

// CallResult is the normalized result of calling an MCP tool.
type CallResult struct {
	Content []ContentBlock `json:"content,omitempty"`
	Text    string         `json:"text"`
	IsError bool           `json:"is_error"`
}

// JSON-RPC 2.0 wire types.
type rpcRequest struct {
	JSONRPC string `json:"jsonrpc"`
	ID      int64  `json:"id"`
	Method  string `json:"method"`
	Params  any    `json:"params,omitempty"`
}

type rpcNotification struct {
	JSONRPC string `json:"jsonrpc"`
	Method  string `json:"method"`
	Params  any    `json:"params,omitempty"`
}

type rpcError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}
