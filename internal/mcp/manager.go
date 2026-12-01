package mcp

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/openinfer/openinfer-studio/internal/auth"
)

type liveState struct {
	client          *Client
	state           string // disconnected|connecting|connected|error
	lastErr         string
	protocolVersion string
	serverInfo      *Implementation
	tools           []ToolInfo
	lastLogs        string
}

// Manager persists MCP server definitions, keeps secrets in the OS keychain,
// supervises active connections, and exposes discovered tools.
type Manager struct {
	db      *sql.DB
	events  EventSink
	log     *slog.Logger
	secrets SecretStore

	mu   sync.RWMutex
	live map[string]*liveState
}

func NewManager(db *sql.DB, events EventSink, log *slog.Logger) *Manager {
	return &Manager{
		db:      db,
		events:  events,
		log:     log,
		secrets: osKeychain{},
		live:    map[string]*liveState{},
	}
}

// SetSecrets overrides the OS keychain store (used by unit tests).
func (m *Manager) SetSecrets(s SecretStore) {
	if s != nil {
		m.secrets = s
	}
}

func nowRFC3339() string { return time.Now().UTC().Format(time.RFC3339Nano) }

func secretEnvKey(serverID, k string) string    { return "mcp:" + serverID + ":env:" + k }
func secretHeaderKey(serverID, k string) string { return "mcp:" + serverID + ":hdr:" + k }

func (m *Manager) publish(event string, payload any) {
	if m.events != nil {
		m.events.Publish(event, payload)
	}
}

func (m *Manager) loadConfig(id string) (*ServerConfig, error) {
	var c ServerConfig
	var argsJSON, envJSON, hdrJSON string
	var enabled, autoApprove int
	err := m.db.QueryRow(`SELECT id,name,transport,command,args_json,cwd,url,env_json,headers_json,enabled,auto_approve,created_at,updated_at
		FROM mcp_servers WHERE id=?`, id).
		Scan(&c.ID, &c.Name, &c.Transport, &c.Command, &argsJSON, &c.Cwd, &c.URL, &envJSON, &hdrJSON, &enabled, &autoApprove, &c.CreatedAt, &c.UpdatedAt)
	if err != nil {
		return nil, err
	}
	_ = json.Unmarshal([]byte(argsJSON), &c.Args)
	if c.Args == nil {
		c.Args = []string{}
	}
	c.Env = map[string]string{}
	_ = json.Unmarshal([]byte(envJSON), &c.Env)
	c.Headers = map[string]string{}
	_ = json.Unmarshal([]byte(hdrJSON), &c.Headers)
	c.Enabled = enabled == 1
	c.AutoApprove = autoApprove == 1
	return &c, nil
}

func (m *Manager) listConfigs() ([]ServerConfig, error) {
	rows, err := m.db.Query(`SELECT id,name,transport,command,args_json,cwd,url,env_json,headers_json,enabled,auto_approve,created_at,updated_at
		FROM mcp_servers ORDER BY lower(name), created_at`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ServerConfig
	for rows.Next() {
		var c ServerConfig
		var argsJSON, envJSON, hdrJSON string
		var enabled, autoApprove int
		if err := rows.Scan(&c.ID, &c.Name, &c.Transport, &c.Command, &argsJSON, &c.Cwd, &c.URL, &envJSON, &hdrJSON, &enabled, &autoApprove, &c.CreatedAt, &c.UpdatedAt); err != nil {
			return nil, err
		}
		_ = json.Unmarshal([]byte(argsJSON), &c.Args)
		if c.Args == nil {
			c.Args = []string{}
		}
		c.Env = map[string]string{}
		_ = json.Unmarshal([]byte(envJSON), &c.Env)
		c.Headers = map[string]string{}
		_ = json.Unmarshal([]byte(hdrJSON), &c.Headers)
		c.Enabled = enabled == 1
		c.AutoApprove = autoApprove == 1
		out = append(out, c)
	}
	return out, nil
}

func (m *Manager) toView(c ServerConfig) ServerView {
	m.mu.RLock()
	ls := m.live[c.ID]
	var state, lastErr, proto string
	var info *Implementation
	var tools []ToolInfo
	if ls != nil {
		state = ls.state
		lastErr = ls.lastErr
		proto = ls.protocolVersion
		info = ls.serverInfo
		tools = append([]ToolInfo(nil), ls.tools...)
	}
	m.mu.RUnlock()
	if state == "" {
		state = "disconnected"
	}
	if tools == nil {
		tools = []ToolInfo{}
	}
	envSafe := map[string]string{}
	secretEnv := []string{}
	for k, v := range c.Env {
		if v == keychainSentinel || auth.IsSensitiveKey(k) {
			secretEnv = append(secretEnv, k)
		} else {
			envSafe[k] = v
		}
	}
	sort.Strings(secretEnv)

	hdrSafe := map[string]string{}
	secretHdr := []string{}
	for k, v := range c.Headers {
		if v == keychainSentinel || auth.IsSensitiveKey(k) {
			secretHdr = append(secretHdr, k)
		} else {
			hdrSafe[k] = v
		}
	}
	sort.Strings(secretHdr)

	return ServerView{
		ID:               c.ID,
		Name:             c.Name,
		Transport:        c.Transport,
		Command:          c.Command,
		Args:             c.Args,
		Cwd:              c.Cwd,
		URL:              c.URL,
		Env:              envSafe,
		SecretEnvKeys:    secretEnv,
		Headers:          hdrSafe,
		SecretHeaderKeys: secretHdr,
		Enabled:          c.Enabled,
		AutoApprove:      c.AutoApprove,
		State:            state,
		Error:            lastErr,
		ProtocolVersion:  proto,
		ServerInfo:       info,
		Tools:            tools,
		ToolCount:        len(tools),
		CreatedAt:        c.CreatedAt,
		UpdatedAt:        c.UpdatedAt,
	}
}

func validateInput(in *ServerInput) error {
	in.Name = strings.TrimSpace(in.Name)
	if in.Name == "" {
		return errors.New("server name is required")
	}
	if len(in.Name) > 64 {
		return errors.New("server name must be 64 characters or fewer")
	}
	in.Transport = strings.ToLower(strings.TrimSpace(in.Transport))
	if in.Transport == "" {
		if strings.TrimSpace(in.URL) != "" {
			in.Transport = "http"
		} else {
			in.Transport = "stdio"
		}
	}
	switch in.Transport {
	case "stdio":
		in.Command = strings.TrimSpace(in.Command)
		if in.Command == "" {
			return errors.New("stdio MCP server requires a command")
		}
	case "http", "sse":
		in.Transport = "http"
		in.URL = strings.TrimSpace(in.URL)
		u, err := url.Parse(in.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return errors.New("http MCP server requires a valid http:// or https:// URL")
		}
	default:
		return fmt.Errorf("unsupported MCP transport %q (use stdio or http)", in.Transport)
	}
	if in.Args == nil {
		in.Args = []string{}
	}
	return nil
}

// storeMapSecrets separates sensitive entries into the OS keychain and returns
// the sanitized map safe to persist in SQLite.
func (m *Manager) storeMapSecrets(serverID string, existing, incoming map[string]string, keyFn func(string, string) string) (map[string]string, error) {
	sanitized := map[string]string{}
	// Clean up removed secret keys.
	for k, v := range existing {
		if v == keychainSentinel || auth.IsSensitiveKey(k) {
			if _, keep := incoming[k]; !keep {
				_ = m.secrets.Delete(keyFn(serverID, k))
			}
		}
	}
	for rawK, v := range incoming {
		k := strings.TrimSpace(rawK)
		if k == "" {
			continue
		}
		if auth.IsSensitiveKey(k) {
			// Sentinel or empty string keeps an existing secret on update.
			if v == keychainSentinel || (v == "" && existing[k] == keychainSentinel) {
				sanitized[k] = keychainSentinel
				continue
			}
			if v == "" {
				continue
			}
			if err := m.secrets.Store(keyFn(serverID, k), v); err != nil {
				return nil, fmt.Errorf("storing secret %q in OS keychain: %w", k, err)
			}
			sanitized[k] = keychainSentinel
		} else {
			sanitized[k] = v
		}
	}
	return sanitized, nil
}

// resolveMapSecrets rehydrates keychain values in memory right before launching
// a process or sending HTTP requests.
func (m *Manager) resolveMapSecrets(serverID string, stored map[string]string, keyFn func(string, string) string) map[string]string {
	out := make(map[string]string, len(stored))
	for k, v := range stored {
		if v == keychainSentinel {
			if secret := m.secrets.Load(keyFn(serverID, k)); secret != "" {
				out[k] = secret
			}
		} else {
			out[k] = v
		}
	}
	return out
}

func (m *Manager) List() ([]ServerView, error) {
	cfgs, err := m.listConfigs()
	if err != nil {
		return nil, err
	}
	out := make([]ServerView, 0, len(cfgs))
	for _, c := range cfgs {
		out = append(out, m.toView(c))
	}
	return out, nil
}

func (m *Manager) Get(id string) (*ServerView, error) {
	cfg, err := m.loadConfig(id)
	if err != nil {
		return nil, err
	}
	v := m.toView(*cfg)
	return &v, nil
}

func (m *Manager) Create(in ServerInput) (*ServerView, error) {
	if err := validateInput(&in); err != nil {
		return nil, err
	}
	id := uuid.NewString()
	envSafe, err := m.storeMapSecrets(id, nil, in.Env, secretEnvKey)
	if err != nil {
		return nil, err
	}
	hdrSafe, err := m.storeMapSecrets(id, nil, in.Headers, secretHeaderKey)
	if err != nil {
		return nil, err
	}
	enabled := 1
	if in.Enabled != nil && !*in.Enabled {
		enabled = 0
	}
	autoApprove := 0
	if in.AutoApprove != nil && *in.AutoApprove {
		autoApprove = 1
	}
	argsJSON, _ := json.Marshal(in.Args)
	envJSON, _ := json.Marshal(envSafe)
	hdrJSON, _ := json.Marshal(hdrSafe)
	ts := nowRFC3339()

	_, err = m.db.Exec(`INSERT INTO mcp_servers
		(id,name,transport,command,args_json,cwd,url,env_json,headers_json,enabled,auto_approve,created_at,updated_at)
		VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		id, in.Name, in.Transport, in.Command, string(argsJSON), strings.TrimSpace(in.Cwd),
		in.URL, string(envJSON), string(hdrJSON), enabled, autoApprove, ts, ts)
	if err != nil {
		// Roll back stored secrets on DB failure (e.g., duplicate name).
		for k, v := range envSafe {
			if v == keychainSentinel {
				_ = m.secrets.Delete(secretEnvKey(id, k))
			}
		}
		for k, v := range hdrSafe {
			if v == keychainSentinel {
				_ = m.secrets.Delete(secretHeaderKey(id, k))
			}
		}
		return nil, err
	}
	v, err := m.Get(id)
	if err != nil {
		return nil, err
	}
	m.publish("mcp.server_state", map[string]any{"id": v.ID, "name": v.Name, "state": v.State, "tool_count": 0})
	return v, nil
}

func (m *Manager) Update(id string, in ServerInput) (*ServerView, error) {
	existing, err := m.loadConfig(id)
	if err != nil {
		return nil, err
	}
	if err := validateInput(&in); err != nil {
		return nil, err
	}
	envIn := in.Env
	if envIn == nil {
		envIn = existing.Env
	}
	hdrIn := in.Headers
	if hdrIn == nil {
		hdrIn = existing.Headers
	}
	envSafe, err := m.storeMapSecrets(id, existing.Env, envIn, secretEnvKey)
	if err != nil {
		return nil, err
	}
	hdrSafe, err := m.storeMapSecrets(id, existing.Headers, hdrIn, secretHeaderKey)
	if err != nil {
		return nil, err
	}
	enabled := existing.Enabled
	if in.Enabled != nil {
		enabled = *in.Enabled
	}
	autoApprove := existing.AutoApprove
	if in.AutoApprove != nil {
		autoApprove = *in.AutoApprove
	}
	enInt, aaInt := 0, 0
	if enabled {
		enInt = 1
	}
	if autoApprove {
		aaInt = 1
	}
	argsJSON, _ := json.Marshal(in.Args)
	envJSON, _ := json.Marshal(envSafe)
	hdrJSON, _ := json.Marshal(hdrSafe)

	_, err = m.db.Exec(`UPDATE mcp_servers SET
		name=?, transport=?, command=?, args_json=?, cwd=?, url=?, env_json=?, headers_json=?,
		enabled=?, auto_approve=?, updated_at=? WHERE id=?`,
		in.Name, in.Transport, in.Command, string(argsJSON), strings.TrimSpace(in.Cwd),
		in.URL, string(envJSON), string(hdrJSON), enInt, aaInt, nowRFC3339(), id)
	if err != nil {
		return nil, err
	}
	if !enabled {
		_, _ = m.Disconnect(id)
	}
	m.publish("tools.updated", map[string]any{"reason": "mcp_server_updated", "server_id": id})
	return m.Get(id)
}

func (m *Manager) Delete(id string) error {
	existing, err := m.loadConfig(id)
	if err != nil {
		return err
	}
	_, _ = m.Disconnect(id)
	for k, v := range existing.Env {
		if v == keychainSentinel {
			_ = m.secrets.Delete(secretEnvKey(id, k))
		}
	}
	for k, v := range existing.Headers {
		if v == keychainSentinel {
			_ = m.secrets.Delete(secretHeaderKey(id, k))
		}
	}
	if _, err := m.db.Exec(`DELETE FROM mcp_servers WHERE id=?`, id); err != nil {
		return err
	}
	m.mu.Lock()
	delete(m.live, id)
	m.mu.Unlock()
	m.publish("mcp.server_state", map[string]any{"id": id, "name": existing.Name, "state": "deleted", "tool_count": 0})
	m.publish("tools.updated", map[string]any{"reason": "mcp_server_deleted", "server_id": id})
	return nil
}

// Connect starts (or restarts) the connection to an MCP server and discovers its tools.
func (m *Manager) Connect(ctx context.Context, id string) (*ServerView, error) {
	cfg, err := m.loadConfig(id)
	if err != nil {
		return nil, err
	}
	// Disconnect any previous client cleanly first.
	m.closeClient(id)

	m.mu.Lock()
	m.live[id] = &liveState{state: "connecting"}
	m.mu.Unlock()
	m.publish("mcp.server_state", map[string]any{"id": id, "name": cfg.Name, "state": "connecting", "tool_count": 0})

	onNotify := func(method string) {
		if method == "notifications/tools/list_changed" {
			refreshCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			m.refreshServerTools(refreshCtx, id)
		}
	}

	var tr transport
	switch cfg.Transport {
	case "http":
		hdrs := m.resolveMapSecrets(id, cfg.Headers, secretHeaderKey)
		tr = newHTTPTransport(cfg.URL, hdrs, onNotify)
	default:
		env := m.resolveMapSecrets(id, cfg.Env, secretEnvKey)
		tr = newStdioTransport(cfg.Name, cfg.Command, cfg.Args, cfg.Cwd, env, onNotify)
	}
	client := newClient(cfg.ID, cfg.Name, tr)

	connCtx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	if err := client.Connect(connCtx); err != nil {
		m.mu.Lock()
		m.live[id] = &liveState{state: "error", lastErr: err.Error(), lastLogs: client.Logs()}
		m.mu.Unlock()
		if m.log != nil {
			m.log.Warn("mcp connect failed", "server", cfg.Name, "err", err)
		}
		m.publish("mcp.server_state", map[string]any{"id": id, "name": cfg.Name, "state": "error", "error": err.Error(), "tool_count": 0})
		v := m.toView(*cfg)
		return &v, err
	}

	tools, err := client.ListTools(connCtx)
	if err != nil {
		logs := client.Logs()
		_ = client.Close()
		m.mu.Lock()
		m.live[id] = &liveState{state: "error", lastErr: err.Error(), lastLogs: logs}
		m.mu.Unlock()
		m.publish("mcp.server_state", map[string]any{"id": id, "name": cfg.Name, "state": "error", "error": err.Error(), "tool_count": 0})
		v := m.toView(*cfg)
		return &v, err
	}

	m.mu.Lock()
	m.live[id] = &liveState{
		client:          client,
		state:           "connected",
		protocolVersion: client.protoVer,
		serverInfo:      client.serverInfo,
		tools:           tools,
	}
	m.mu.Unlock()
	if m.log != nil {
		m.log.Info("mcp connected", "server", cfg.Name, "transport", cfg.Transport, "tools", len(tools))
	}
	m.publish("mcp.server_state", map[string]any{"id": id, "name": cfg.Name, "state": "connected", "tool_count": len(tools)})
	m.publish("tools.updated", map[string]any{"reason": "mcp_connected", "server_id": id})
	v := m.toView(*cfg)
	return &v, nil
}

func (m *Manager) refreshServerTools(ctx context.Context, id string) {
	m.mu.RLock()
	ls := m.live[id]
	var c *Client
	if ls != nil {
		c = ls.client
	}
	m.mu.RUnlock()
	if c == nil {
		return
	}
	tools, err := c.ListTools(ctx)
	if err != nil {
		return
	}
	m.mu.Lock()
	if cur := m.live[id]; cur != nil && cur.client == c {
		cur.tools = tools
	}
	m.mu.Unlock()
	m.publish("mcp.server_state", map[string]any{"id": id, "name": c.serverName, "state": "connected", "tool_count": len(tools)})
	m.publish("tools.updated", map[string]any{"reason": "mcp_tools_changed", "server_id": id})
}

func (m *Manager) closeClient(id string) {
	m.mu.Lock()
	ls := m.live[id]
	var c *Client
	if ls != nil && ls.client != nil {
		c = ls.client
		ls.lastLogs = c.Logs()
		ls.client = nil
		ls.tools = nil
		ls.state = "disconnected"
		ls.lastErr = ""
	}
	m.mu.Unlock()
	if c != nil {
		_ = c.Close()
	}
}

func (m *Manager) Disconnect(id string) (*ServerView, error) {
	cfg, err := m.loadConfig(id)
	if err != nil {
		return nil, err
	}
	m.closeClient(id)
	m.publish("mcp.server_state", map[string]any{"id": id, "name": cfg.Name, "state": "disconnected", "tool_count": 0})
	m.publish("tools.updated", map[string]any{"reason": "mcp_disconnected", "server_id": id})
	v := m.toView(*cfg)
	return &v, nil
}

// StartEnabled connects all enabled MCP servers in parallel in the background.
func (m *Manager) StartEnabled(ctx context.Context) {
	cfgs, err := m.listConfigs()
	if err != nil {
		return
	}
	for _, cfg := range cfgs {
		if !cfg.Enabled {
			continue
		}
		id := cfg.ID
		go func() {
			cctx, cancel := context.WithTimeout(ctx, 25*time.Second)
			defer cancel()
			_, _ = m.Connect(cctx, id)
		}()
	}
}

// StopAll disconnects every live MCP client and terminates stdio child trees.
func (m *Manager) StopAll() {
	m.mu.Lock()
	var clients []*Client
	for _, ls := range m.live {
		if ls != nil && ls.client != nil {
			clients = append(clients, ls.client)
			ls.client = nil
			ls.state = "disconnected"
		}
	}
	m.mu.Unlock()
	for _, c := range clients {
		_ = c.Close()
	}
}

// Logs returns the redacted diagnostic/stderr log tail for a server.
func (m *Manager) Logs(id string) string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	ls := m.live[id]
	if ls == nil {
		return ""
	}
	if ls.client != nil {
		return ls.client.Logs()
	}
	return ls.lastLogs
}

// AllTools returns discovered tools across all enabled, connected MCP servers.
func (m *Manager) AllTools() []ToolInfo {
	cfgs, err := m.listConfigs()
	if err != nil {
		return nil
	}
	enabled := map[string]bool{}
	for _, c := range cfgs {
		if c.Enabled {
			enabled[c.ID] = true
		}
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	var out []ToolInfo
	for _, c := range cfgs {
		if !enabled[c.ID] {
			continue
		}
		if ls := m.live[c.ID]; ls != nil && ls.state == "connected" {
			out = append(out, ls.tools...)
		}
	}
	return out
}

// ServerAutoApprove reports whether the user marked an MCP server as trusted.
func (m *Manager) ServerAutoApprove(serverID string) bool {
	cfg, err := m.loadConfig(serverID)
	if err != nil {
		return false
	}
	return cfg.AutoApprove
}

// CallTool invokes a tool on a server, auto-connecting once if enabled and disconnected.
func (m *Manager) CallTool(ctx context.Context, serverID, toolName string, args json.RawMessage) (*CallResult, error) {
	m.mu.RLock()
	ls := m.live[serverID]
	var c *Client
	if ls != nil {
		c = ls.client
	}
	m.mu.RUnlock()

	if c == nil {
		cfg, err := m.loadConfig(serverID)
		if err != nil {
			return nil, fmt.Errorf("mcp server not found: %w", err)
		}
		if !cfg.Enabled {
			return nil, fmt.Errorf("mcp server %q is disabled", cfg.Name)
		}
		if _, err := m.Connect(ctx, serverID); err != nil {
			return nil, fmt.Errorf("connecting to mcp server %q: %w", cfg.Name, err)
		}
		m.mu.RLock()
		if cur := m.live[serverID]; cur != nil {
			c = cur.client
		}
		m.mu.RUnlock()
		if c == nil {
			return nil, fmt.Errorf("mcp server %q is not connected", cfg.Name)
		}
	}
	return c.CallTool(ctx, toolName, args)
}

// ImportJSON parses standard mcp.json ({"mcpServers": { "name": {...} }}) and
// creates or updates each server entry.
func (m *Manager) ImportJSON(raw []byte) ([]ServerView, error) {
	var doc struct {
		MCPServers map[string]struct {
			Transport   string            `json:"transport"`
			Type        string            `json:"type"`
			Command     string            `json:"command"`
			Args        []string          `json:"args"`
			Cwd         string            `json:"cwd"`
			URL         string            `json:"url"`
			ServerURL   string            `json:"serverUrl"`
			Env         map[string]string `json:"env"`
			Headers     map[string]string `json:"headers"`
			AutoApprove bool              `json:"auto_approve"`
		} `json:"mcpServers"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("invalid mcp.json: %w", err)
	}
	if len(doc.MCPServers) == 0 {
		return nil, errors.New(`no entries found under "mcpServers"`)
	}
	existing, _ := m.listConfigs()
	byName := map[string]string{}
	for _, c := range existing {
		byName[strings.ToLower(c.Name)] = c.ID
	}

	names := make([]string, 0, len(doc.MCPServers))
	for name := range doc.MCPServers {
		names = append(names, name)
	}
	sort.Strings(names)

	var views []ServerView
	for _, name := range names {
		entry := doc.MCPServers[name]
		tr := entry.Transport
		if tr == "" {
			tr = entry.Type
		}
		u := entry.URL
		if u == "" {
			u = entry.ServerURL
		}
		if tr == "" {
			if u != "" {
				tr = "http"
			} else {
				tr = "stdio"
			}
		}
		t := true
		aa := entry.AutoApprove
		in := ServerInput{
			Name:        name,
			Transport:   tr,
			Command:     entry.Command,
			Args:        entry.Args,
			Cwd:         entry.Cwd,
			URL:         u,
			Env:         entry.Env,
			Headers:     entry.Headers,
			Enabled:     &t,
			AutoApprove: &aa,
		}
		var (
			v   *ServerView
			err error
		)
		if id, ok := byName[strings.ToLower(strings.TrimSpace(name))]; ok {
			v, err = m.Update(id, in)
		} else {
			v, err = m.Create(in)
		}
		if err != nil {
			return views, fmt.Errorf("importing server %q: %w", name, err)
		}
		views = append(views, *v)
	}
	return views, nil
}
