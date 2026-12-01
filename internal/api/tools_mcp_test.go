package api

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/openinfer/openinfer-studio/internal/config"
	"github.com/openinfer/openinfer-studio/internal/database"
	"github.com/openinfer/openinfer-studio/internal/instances"
	"github.com/openinfer/openinfer-studio/internal/mcp"
	"github.com/openinfer/openinfer-studio/internal/models"
	"github.com/openinfer/openinfer-studio/internal/tools"
	"github.com/openinfer/openinfer-studio/migrations"
)

type apiMemSecrets struct{ m map[string]string }

func (s *apiMemSecrets) Store(k, v string) error { s.m[k] = v; return nil }
func (s *apiMemSecrets) Load(k string) string    { return s.m[k] }
func (s *apiMemSecrets) Delete(k string) error   { delete(s.m, k); return nil }

func TestToolsAndMCPHandlers(t *testing.T) {
	db, err := database.Open(t.TempDir(), migrations.FS)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	settings := config.NewSettings(db.DB)
	hub := NewHub()
	mcpMgr := mcp.NewManager(db.DB, hub, slog.New(slog.NewTextHandler(io.Discard, nil)))
	mcpMgr.SetSecrets(&apiMemSecrets{m: map[string]string{}})
	defer mcpMgr.StopAll()
	toolReg := tools.NewRegistry(settings, mcpMgr, hub)
	lib := models.NewLibrary(db.DB, t.TempDir(), hub, slog.New(slog.NewTextHandler(io.Discard, nil)))

	h := &handlers{d: &Deps{Hub: hub, DB: db, Settings: settings, MCP: mcpMgr, Tools: toolReg, Lib: lib}}

	// 1) GET /api/v1/tools defaults to disabled.
	rec := httptest.NewRecorder()
	h.getTools(rec, httptest.NewRequest(http.MethodGet, "/api/v1/tools", nil))
	if rec.Code != 200 {
		t.Fatalf("getTools status = %d", rec.Code)
	}
	var cat tools.Catalog
	if err := json.Unmarshal(rec.Body.Bytes(), &cat); err != nil {
		t.Fatal(err)
	}
	if cat.Config.Enabled || len(cat.ActiveTools) != 0 {
		t.Fatalf("unexpected default tools catalog: %+v", cat)
	}

	// 2) PUT /api/v1/tools/config enables master switch + filesystem_read.
	body := bytes.NewBufferString(`{"enabled":true,"approval_mode":"ask","builtins":{"filesystem_read":true}}`)
	rec = httptest.NewRecorder()
	h.putToolsConfig(rec, httptest.NewRequest(http.MethodPut, "/api/v1/tools/config", body))
	if rec.Code != 200 {
		t.Fatalf("putToolsConfig status = %d: %s", rec.Code, rec.Body.String())
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &cat); err != nil {
		t.Fatal(err)
	}
	if !cat.Config.Enabled || len(cat.ActiveTools) != 4 {
		t.Fatalf("expected 4 filesystem_read tools active, got %d (enabled=%v)", len(cat.ActiveTools), cat.Config.Enabled)
	}

	// 3) applyChatTemplateDefaults enables --jinja when tools.enabled == "1".
	_, err = db.Exec(`INSERT INTO models(id,alias,primary_path,architecture,metadata_json,created_at,updated_at)
		VALUES ('m1','Plain Llama','/tmp/m.gguf','llama','{}','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')`)
	if err != nil {
		t.Fatal(err)
	}
	ls := instances.DefaultSettings()
	h.applyChatTemplateDefaults("m1", &ls)
	if ls.Jinja == nil || !*ls.Jinja {
		t.Fatal("expected --jinja default on when tools.enabled == 1")
	}

	// 4) Create + List + Delete MCP server via handlers.
	createBody := bytes.NewBufferString(`{"name":"demo","transport":"http","url":"https://example.com/mcp","enabled":false}`)
	rec = httptest.NewRecorder()
	h.createMCPServer(rec, httptest.NewRequest(http.MethodPost, "/api/v1/mcp/servers", createBody))
	if rec.Code != 201 {
		t.Fatalf("createMCPServer status = %d: %s", rec.Code, rec.Body.String())
	}
	var created mcp.ServerView
	_ = json.Unmarshal(rec.Body.Bytes(), &created)

	rec = httptest.NewRecorder()
	h.listMCPServers(rec, httptest.NewRequest(http.MethodGet, "/api/v1/mcp/servers", nil))
	if rec.Code != 200 || !bytes.Contains(rec.Body.Bytes(), []byte(`"demo"`)) {
		t.Fatalf("listMCPServers failed: %d %s", rec.Code, rec.Body.String())
	}

	delReq := httptest.NewRequest(http.MethodDelete, "/api/v1/mcp/servers/"+created.ID, nil)
	delReq.SetPathValue("id", created.ID)
	rec = httptest.NewRecorder()
	h.deleteMCPServer(rec, delReq)
	if rec.Code != 200 {
		t.Fatalf("deleteMCPServer status = %d: %s", rec.Code, rec.Body.String())
	}
}
