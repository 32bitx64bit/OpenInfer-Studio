// Package tools provides OpenInfer Studio's unified tool registry, combining
// opt-in built-in system tools (filesystem, argv command execution, system
// info/control, web fetch) with tools discovered from connected MCP servers,
// gated by settings and interactive per-call user approval.
package tools

import (
	"encoding/json"
	"strconv"
	"strings"

	"github.com/openinfer/openinfer-studio/internal/config"
)

const (
	SettingEnabled           = "tools.enabled"
	SettingApprovalMode      = "tools.approval_mode"
	SettingAllowedRoots      = "tools.allowed_roots"
	SettingCommandTimeoutSec = "tools.command_timeout_sec"
	SettingMaxIterations     = "tools.max_iterations"

	SettingBuiltinFSRead     = "tools.builtin.filesystem_read"
	SettingBuiltinFSWrite    = "tools.builtin.filesystem_write"
	SettingBuiltinRunCommand = "tools.builtin.run_command"
	SettingBuiltinSystemInfo = "tools.builtin.system_info"
	SettingBuiltinWebFetch   = "tools.builtin.web_fetch"

	ApprovalAsk    = "ask"
	ApprovalAskAll = "ask_all"
	ApprovalAuto   = "auto"

	CategoryFSRead     = "filesystem_read"
	CategoryFSWrite    = "filesystem_write"
	CategoryRunCommand = "run_command"
	CategorySystemInfo = "system_info"
	CategoryWebFetch   = "web_fetch"
	CategoryMCP        = "mcp"
)

// EventSink publishes backend WebSocket events.
type EventSink interface {
	Publish(event string, payload any)
}

// Config captures the persisted tool and safety policy from Settings.
type Config struct {
	Enabled           bool            `json:"enabled"`
	ApprovalMode      string          `json:"approval_mode"` // ask|ask_all|auto
	AllowedRoots      []string        `json:"allowed_roots"`
	CommandTimeoutSec int             `json:"command_timeout_sec"`
	MaxIterations     int             `json:"max_iterations"`
	Builtins          map[string]bool `json:"builtins"`
}

// LoadConfig reads tool policy from Settings, applying safe defaults (all off).
func LoadConfig(s *config.Settings) Config {
	cfg := Config{
		Enabled:           false,
		ApprovalMode:      ApprovalAsk,
		AllowedRoots:      []string{},
		CommandTimeoutSec: 30,
		MaxIterations:     10,
		Builtins: map[string]bool{
			CategoryFSRead:     false,
			CategoryFSWrite:    false,
			CategoryRunCommand: false,
			CategorySystemInfo: false,
			CategoryWebFetch:   false,
		},
	}
	if s == nil {
		return cfg
	}
	cfg.Enabled = s.Get(SettingEnabled, "0") == "1"
	switch mode := strings.ToLower(strings.TrimSpace(s.Get(SettingApprovalMode, ApprovalAsk))); mode {
	case ApprovalAsk, ApprovalAskAll, ApprovalAuto:
		cfg.ApprovalMode = mode
	}
	cfg.AllowedRoots = parseRoots(s.Get(SettingAllowedRoots, ""))
	if n, err := strconv.Atoi(strings.TrimSpace(s.Get(SettingCommandTimeoutSec, "30"))); err == nil {
		cfg.CommandTimeoutSec = clampInt(n, 5, 300)
	}
	if n, err := strconv.Atoi(strings.TrimSpace(s.Get(SettingMaxIterations, "10"))); err == nil {
		cfg.MaxIterations = clampInt(n, 1, 50)
	}
	cfg.Builtins[CategoryFSRead] = s.Get(SettingBuiltinFSRead, "0") == "1"
	cfg.Builtins[CategoryFSWrite] = s.Get(SettingBuiltinFSWrite, "0") == "1"
	cfg.Builtins[CategoryRunCommand] = s.Get(SettingBuiltinRunCommand, "0") == "1"
	cfg.Builtins[CategorySystemInfo] = s.Get(SettingBuiltinSystemInfo, "0") == "1"
	cfg.Builtins[CategoryWebFetch] = s.Get(SettingBuiltinWebFetch, "0") == "1"
	return cfg
}

// Save persists Config back into the settings table.
func (c Config) Save(s *config.Settings) error {
	if s == nil {
		return nil
	}
	boolStr := func(b bool) string {
		if b {
			return "1"
		}
		return "0"
	}
	mode := c.ApprovalMode
	if mode != ApprovalAsk && mode != ApprovalAskAll && mode != ApprovalAuto {
		mode = ApprovalAsk
	}
	pairs := map[string]string{
		SettingEnabled:           boolStr(c.Enabled),
		SettingApprovalMode:      mode,
		SettingAllowedRoots:      strings.Join(cleanRoots(c.AllowedRoots), "\n"),
		SettingCommandTimeoutSec: strconv.Itoa(clampInt(c.CommandTimeoutSec, 5, 300)),
		SettingMaxIterations:     strconv.Itoa(clampInt(c.MaxIterations, 1, 50)),
	}
	if c.Builtins != nil {
		if v, ok := c.Builtins[CategoryFSRead]; ok {
			pairs[SettingBuiltinFSRead] = boolStr(v)
		}
		if v, ok := c.Builtins[CategoryFSWrite]; ok {
			pairs[SettingBuiltinFSWrite] = boolStr(v)
		}
		if v, ok := c.Builtins[CategoryRunCommand]; ok {
			pairs[SettingBuiltinRunCommand] = boolStr(v)
		}
		if v, ok := c.Builtins[CategorySystemInfo]; ok {
			pairs[SettingBuiltinSystemInfo] = boolStr(v)
		}
		if v, ok := c.Builtins[CategoryWebFetch]; ok {
			pairs[SettingBuiltinWebFetch] = boolStr(v)
		}
	}
	for k, v := range pairs {
		if err := s.Set(k, v); err != nil {
			return err
		}
	}
	return nil
}

func parseRoots(raw string) []string {
	var out []string
	for _, line := range strings.FieldsFunc(raw, func(r rune) bool { return r == '\n' || r == '\r' || r == ',' }) {
		if p := strings.TrimSpace(line); p != "" {
			out = append(out, p)
		}
	}
	if out == nil {
		return []string{}
	}
	return out
}

func cleanRoots(in []string) []string {
	var out []string
	for _, r := range in {
		if p := strings.TrimSpace(r); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// Definition describes one callable tool exposed to the LLM and UI.
type Definition struct {
	Name         string          `json:"name"`
	OriginalName string          `json:"original_name,omitempty"`
	Source       string          `json:"source"` // "builtin" | "mcp"
	Category     string          `json:"category"`
	ServerID     string          `json:"server_id,omitempty"`
	ServerName   string          `json:"server_name,omitempty"`
	Description  string          `json:"description"`
	Parameters   json.RawMessage `json:"parameters"`
	Dangerous    bool            `json:"dangerous"`
}

// BuiltinGroup summarizes a built-in tool group for the Settings UI.
type BuiltinGroup struct {
	ID          string   `json:"id"`
	SettingKey  string   `json:"setting_key"`
	Label       string   `json:"label"`
	Description string   `json:"description"`
	Dangerous   bool     `json:"dangerous"`
	Enabled     bool     `json:"enabled"`
	Tools       []string `json:"tools"`
}

// PendingApproval represents a tool call paused waiting for user approval.
type PendingApproval struct {
	CallID     string `json:"call_id"`
	ConvID     string `json:"conv_id"`
	MessageID  string `json:"message_id"`
	Name       string `json:"name"`
	Source     string `json:"source"`
	ServerName string `json:"server_name,omitempty"`
	Arguments  string `json:"arguments"`
	Dangerous  bool   `json:"dangerous"`
	CreatedAt  string `json:"created_at"`
}

// Catalog is the full response returned by GET /api/v1/tools.
type Catalog struct {
	Config           Config            `json:"config"`
	BuiltinGroups    []BuiltinGroup    `json:"builtin_groups"`
	ActiveTools      []Definition      `json:"active_tools"`
	PendingApprovals []PendingApproval `json:"pending_approvals"`
}

// ExecResult is the outcome of executing a tool call.
type ExecResult struct {
	Output     string
	IsError    bool
	Denied     bool
	DurationMS int64
	Status     string // "done" | "error" | "denied"
	Source     string
	ServerName string
}
