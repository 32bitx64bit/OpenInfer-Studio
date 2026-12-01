package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/openinfer/openinfer-studio/internal/database"
	"github.com/openinfer/openinfer-studio/migrations"
)

type memSecrets struct {
	mu   sync.Mutex
	data map[string]string
}

func newMemSecrets() *memSecrets { return &memSecrets{data: map[string]string{}} }
func (m *memSecrets) Store(k, v string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.data[k] = v
	return nil
}
func (m *memSecrets) Load(k string) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.data[k]
}
func (m *memSecrets) Delete(k string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.data, k)
	return nil
}

// TestHelperMCPStdioProcess runs a minimal real stdio MCP server when invoked
// with GO_WANT_MCP_STDIO_HELPER=1.
func TestHelperMCPStdioProcess(t *testing.T) {
	if os.Getenv("GO_WANT_MCP_STDIO_HELPER") != "1" {
		return
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 64<<10), 2<<20)
	enc := json.NewEncoder(os.Stdout)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if err := json.Unmarshal([]byte(line), &req); err != nil {
			continue
		}
		switch req.Method {
		case "initialize":
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"protocolVersion": ProtocolVersion,
					"serverInfo":      map[string]any{"name": "fake-stdio-mcp", "version": "1.0"},
					"capabilities":    map[string]any{"tools": map[string]any{}},
				},
			})
		case "notifications/initialized":
			// notification; no response
		case "tools/list":
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"tools": []map[string]any{
						{
							"name":        "echo_env",
							"description": "Echo message and check secret env was passed",
							"inputSchema": map[string]any{
								"type":       "object",
								"properties": map[string]any{"msg": map[string]any{"type": "string"}},
							},
						},
					},
				},
			})
		case "tools/call":
			var p struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			}
			_ = json.Unmarshal(req.Params, &p)
			hasToken := os.Getenv("API_TOKEN") == "super-secret-value"
			msg, _ := p.Arguments["msg"].(string)
			_ = enc.Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"content": []map[string]any{
						{"type": "text", "text": fmt.Sprintf("echo:%s|token_ok=%v", msg, hasToken)},
					},
				},
			})
		}
	}
	os.Exit(0)
}

func newTestManager(t *testing.T) (*Manager, *memSecrets, *database.DB) {
	t.Helper()
	db, err := database.Open(t.TempDir(), migrations.FS)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	sec := newMemSecrets()
	mgr := NewManager(db.DB, nil, slog.New(slog.NewTextHandler(io.Discard, nil)))
	mgr.SetSecrets(sec)
	t.Cleanup(mgr.StopAll)
	return mgr, sec, db
}

func TestStdioLifecycleAndSecretIsolation(t *testing.T) {
	mgr, sec, db := newTestManager(t)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}

	srv, err := mgr.Create(ServerInput{
		Name:      "local-echo",
		Transport: "stdio",
		Command:   exe,
		Args:      []string{"-test.run=^TestHelperMCPStdioProcess$"},
		Env: map[string]string{
			"GO_WANT_MCP_STDIO_HELPER": "1",
			"API_TOKEN":                "super-secret-value",
		},
	})
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	// Secret must live in secret store, never plaintext in SQLite or ServerView.
	var rawEnv string
	if err := db.QueryRow(`SELECT env_json FROM mcp_servers WHERE id=?`, srv.ID).Scan(&rawEnv); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(rawEnv, "super-secret-value") {
		t.Fatalf("plaintext secret leaked to SQLite: %s", rawEnv)
	}
	if _, leaked := srv.Env["API_TOKEN"]; leaked {
		t.Fatalf("secret leaked in ServerView.Env: %+v", srv.Env)
	}
	if len(srv.SecretEnvKeys) != 1 || srv.SecretEnvKeys[0] != "API_TOKEN" {
		t.Fatalf("SecretEnvKeys = %v, want [API_TOKEN]", srv.SecretEnvKeys)
	}
	if sec.Load(secretEnvKey(srv.ID, "API_TOKEN")) != "super-secret-value" {
		t.Fatal("secret not stored in secret store")
	}

	ctx := context.Background()
	view, err := mgr.Connect(ctx, srv.ID)
	if err != nil {
		t.Fatalf("Connect failed: %v (logs: %s)", err, mgr.Logs(srv.ID))
	}
	if view.State != "connected" || view.ToolCount != 1 || view.Tools[0].Name != "echo_env" {
		t.Fatalf("unexpected connected view: %+v", view)
	}

	res, err := mgr.CallTool(ctx, srv.ID, "echo_env", json.RawMessage(`{"msg":"hello"}`))
	if err != nil {
		t.Fatalf("CallTool failed: %v", err)
	}
	if res.Text != "echo:hello|token_ok=true" {
		t.Fatalf("got %q, want echo:hello|token_ok=true", res.Text)
	}

	// Update preserving keychain secret via sentinel.
	updated, err := mgr.Update(srv.ID, ServerInput{
		Name:      "local-echo",
		Transport: "stdio",
		Command:   exe,
		Args:      []string{"-test.run=^TestHelperMCPStdioProcess$"},
		Env: map[string]string{
			"GO_WANT_MCP_STDIO_HELPER": "1",
			"API_TOKEN":                keychainSentinel,
		},
	})
	if err != nil {
		t.Fatalf("Update failed: %v", err)
	}
	if len(updated.SecretEnvKeys) != 1 || sec.Load(secretEnvKey(srv.ID, "API_TOKEN")) != "super-secret-value" {
		t.Fatal("update failed to preserve secret")
	}

	// Delete removes secret from keychain too.
	if err := mgr.Delete(srv.ID); err != nil {
		t.Fatalf("Delete failed: %v", err)
	}
	if sec.Load(secretEnvKey(srv.ID, "API_TOKEN")) != "" {
		t.Fatal("secret not deleted on server removal")
	}
}

func TestStreamableHTTPAndSSE(t *testing.T) {
	mgr, _, _ := newTestManager(t)

	var gotAuth string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			w.WriteHeader(http.StatusOK)
			return
		}
		gotAuth = r.Header.Get("Authorization")
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Mcp-Session-Id", "sess-42")
		switch req.Method {
		case "initialize":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"protocolVersion": ProtocolVersion,
					"serverInfo":      map[string]any{"name": "http-mcp"},
				},
			})
		case "notifications/initialized":
			w.WriteHeader(http.StatusAccepted)
		case "tools/list":
			// Respond via Streamable HTTP SSE frame to exercise SSE parser!
			w.Header().Set("Content-Type", "text/event-stream")
			payload, _ := json.Marshal(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"tools": []map[string]any{
						{"name": "weather", "description": "Get weather", "inputSchema": map[string]any{"type": "object"}},
					},
				},
			})
			fmt.Fprintf(w, "event: message\ndata: %s\n\n", payload)
		case "tools/call":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result": map[string]any{
					"content": []map[string]any{{"type": "text", "text": "Sunny 72F"}},
				},
			})
		}
	}))
	defer ts.Close()

	srv, err := mgr.Create(ServerInput{
		Name:      "remote-weather",
		Transport: "http",
		URL:       ts.URL,
		Headers:   map[string]string{"Authorization": "Bearer secret-http-tok"},
	})
	if err != nil {
		t.Fatal(err)
	}
	view, err := mgr.Connect(context.Background(), srv.ID)
	if err != nil {
		t.Fatalf("HTTP connect failed: %v", err)
	}
	if view.State != "connected" || view.ToolCount != 1 {
		t.Fatalf("unexpected HTTP view: %+v", view)
	}
	if gotAuth != "Bearer secret-http-tok" {
		t.Fatalf("auth header = %q, want Bearer secret-http-tok", gotAuth)
	}
	res, err := mgr.CallTool(context.Background(), srv.ID, "weather", json.RawMessage(`{}`))
	if err != nil || res.Text != "Sunny 72F" {
		t.Fatalf("CallTool = %+v, %v", res, err)
	}
}

func TestImportMCPJSON(t *testing.T) {
	mgr, _, _ := newTestManager(t)
	raw := []byte(`{
		"mcpServers": {
			"fs": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]},
			"remote": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer abc"}}
		}
	}`)
	views, err := mgr.ImportJSON(raw)
	if err != nil {
		t.Fatalf("ImportJSON failed: %v", err)
	}
	if len(views) != 2 {
		t.Fatalf("imported %d servers, want 2", len(views))
	}
	// Re-importing updates existing servers cleanly without duplicate-name errors.
	views2, err := mgr.ImportJSON(raw)
	if err != nil || len(views2) != 2 {
		t.Fatalf("re-import failed: %v (%d)", err, len(views2))
	}
}
