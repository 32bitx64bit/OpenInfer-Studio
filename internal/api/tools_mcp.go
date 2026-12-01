package api

import (
	"context"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/openinfer/openinfer-studio/internal/mcp"
	"github.com/openinfer/openinfer-studio/internal/tools"
)

func (h *handlers) getTools(w http.ResponseWriter, r *http.Request) {
	if h.d.Tools == nil {
		writeJSON(w, 200, tools.Catalog{
			Config:           tools.LoadConfig(h.d.Settings),
			BuiltinGroups:    []tools.BuiltinGroup{},
			ActiveTools:      []tools.Definition{},
			PendingApprovals: []tools.PendingApproval{},
		})
		return
	}
	writeJSON(w, 200, h.d.Tools.Catalog())
}

func (h *handlers) putToolsConfig(w http.ResponseWriter, r *http.Request) {
	if h.d.Tools == nil {
		writeErr(w, 500, "tools registry unavailable", nil)
		return
	}
	cur := h.d.Tools.Config()
	var req struct {
		Enabled           *bool           `json:"enabled"`
		ApprovalMode      *string         `json:"approval_mode"`
		AllowedRoots      *[]string       `json:"allowed_roots"`
		CommandTimeoutSec *int            `json:"command_timeout_sec"`
		MaxIterations     *int            `json:"max_iterations"`
		Builtins          map[string]bool `json:"builtins"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	wasEnabled := cur.Enabled
	if req.Enabled != nil {
		cur.Enabled = *req.Enabled
	}
	if req.ApprovalMode != nil {
		switch strings.ToLower(strings.TrimSpace(*req.ApprovalMode)) {
		case tools.ApprovalAsk, tools.ApprovalAskAll, tools.ApprovalAuto:
			cur.ApprovalMode = strings.ToLower(strings.TrimSpace(*req.ApprovalMode))
		default:
			writeErr(w, 400, "invalid approval_mode (use ask, ask_all, or auto)", nil)
			return
		}
	}
	if req.AllowedRoots != nil {
		cur.AllowedRoots = *req.AllowedRoots
	}
	if req.CommandTimeoutSec != nil {
		cur.CommandTimeoutSec = *req.CommandTimeoutSec
	}
	if req.MaxIterations != nil {
		cur.MaxIterations = *req.MaxIterations
	}
	if req.Builtins != nil {
		if cur.Builtins == nil {
			cur.Builtins = map[string]bool{}
		}
		for k, v := range req.Builtins {
			cur.Builtins[k] = v
		}
	}
	if err := h.d.Tools.SaveConfig(cur); err != nil {
		writeErr(w, 500, "saving tools config", err)
		return
	}
	if !wasEnabled && cur.Enabled && h.d.MCP != nil {
		h.d.MCP.StartEnabled(context.Background())
	}
	writeJSON(w, 200, h.d.Tools.Catalog())
}

func (h *handlers) approveToolCall(w http.ResponseWriter, r *http.Request) {
	if h.d.Tools == nil {
		writeErr(w, 500, "tools registry unavailable", nil)
		return
	}
	var req struct {
		Approved     bool `json:"approved"`
		AllowSession bool `json:"allow_session"`
	}
	if !decodeJSON(w, r, &req) {
		return
	}
	convID := r.PathValue("id")
	callID := r.PathValue("call_id")
	if err := h.d.Tools.ResolveApproval(convID, callID, req.Approved, req.AllowSession); err != nil {
		writeErr(w, 404, "pending tool call not found", err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "approved": req.Approved})
}

func (h *handlers) listMCPServers(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeJSON(w, 200, map[string]any{"servers": []mcp.ServerView{}})
		return
	}
	list, err := h.d.MCP.List()
	if err != nil {
		writeErr(w, 500, "listing MCP servers", err)
		return
	}
	if list == nil {
		list = []mcp.ServerView{}
	}
	writeJSON(w, 200, map[string]any{"servers": list})
}

func (h *handlers) createMCPServer(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeErr(w, 500, "MCP manager unavailable", nil)
		return
	}
	var req mcp.ServerInput
	if !decodeJSON(w, r, &req) {
		return
	}
	srv, err := h.d.MCP.Create(req)
	if err != nil {
		writeErr(w, 400, "creating MCP server failed", err)
		return
	}
	if srv.Enabled && h.d.Settings != nil && h.d.Settings.Get(tools.SettingEnabled, "0") == "1" {
		id := srv.ID
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
			defer cancel()
			_, _ = h.d.MCP.Connect(ctx, id)
		}()
	}
	writeJSON(w, 201, srv)
}

func (h *handlers) updateMCPServer(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeErr(w, 500, "MCP manager unavailable", nil)
		return
	}
	var req mcp.ServerInput
	if !decodeJSON(w, r, &req) {
		return
	}
	srv, err := h.d.MCP.Update(r.PathValue("id"), req)
	if err != nil {
		writeErr(w, 400, "updating MCP server failed", err)
		return
	}
	writeJSON(w, 200, srv)
}

func (h *handlers) deleteMCPServer(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeErr(w, 500, "MCP manager unavailable", nil)
		return
	}
	if err := h.d.MCP.Delete(r.PathValue("id")); err != nil {
		writeErr(w, 404, "deleting MCP server failed", err)
		return
	}
	writeJSON(w, 200, map[string]bool{"ok": true})
}

func (h *handlers) connectMCPServer(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeErr(w, 500, "MCP manager unavailable", nil)
		return
	}
	srv, err := h.d.MCP.Connect(r.Context(), r.PathValue("id"))
	if err != nil {
		if srv != nil {
			writeJSON(w, 200, map[string]any{"ok": false, "error": err.Error(), "server": srv})
			return
		}
		writeErr(w, 400, "connecting MCP server failed", err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "server": srv})
}

func (h *handlers) disconnectMCPServer(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeErr(w, 500, "MCP manager unavailable", nil)
		return
	}
	srv, err := h.d.MCP.Disconnect(r.PathValue("id"))
	if err != nil {
		writeErr(w, 404, "disconnecting MCP server failed", err)
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "server": srv})
}

func (h *handlers) testMCPServer(w http.ResponseWriter, r *http.Request) {
	// Test performs a fresh connect + tools/list and returns the server view + tool list.
	h.connectMCPServer(w, r)
}

func (h *handlers) importMCPJSON(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeErr(w, 500, "MCP manager unavailable", nil)
		return
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil {
		writeErr(w, 400, "reading body failed", err)
		return
	}
	views, err := h.d.MCP.ImportJSON(raw)
	if err != nil {
		writeErr(w, 400, "importing mcp.json failed", err)
		return
	}
	if h.d.Settings != nil && h.d.Settings.Get(tools.SettingEnabled, "0") == "1" {
		for _, v := range views {
			if v.Enabled {
				id := v.ID
				go func() {
					ctx, cancel := context.WithTimeout(context.Background(), 25*time.Second)
					defer cancel()
					_, _ = h.d.MCP.Connect(ctx, id)
				}()
			}
		}
	}
	writeJSON(w, 200, map[string]any{"ok": true, "imported": len(views), "servers": views})
}

func (h *handlers) mcpServerLogs(w http.ResponseWriter, r *http.Request) {
	if h.d.MCP == nil {
		writeJSON(w, 200, map[string]string{"log": ""})
		return
	}
	writeJSON(w, 200, map[string]string{"log": h.d.MCP.Logs(r.PathValue("id"))})
}
