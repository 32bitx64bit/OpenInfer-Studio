package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/openinfer/openinfer-studio/internal/config"
	"github.com/openinfer/openinfer-studio/internal/diagnostics"
	"github.com/openinfer/openinfer-studio/internal/mcp"
)

type approvalDecision struct {
	approved     bool
	allowSession bool
	canceled     bool
}

type pendingReq struct {
	info PendingApproval
	ch   chan approvalDecision
}

// Registry unifies built-in system tools and MCP server tools, enforces
// settings policy, and coordinates interactive per-call user approvals.
type Registry struct {
	settings *config.Settings
	mcp      *mcp.Manager
	events   EventSink

	builtins map[string]builtinSpec

	mu             sync.Mutex
	pending        map[string]*pendingReq     // callID -> pending request
	sessionAllowed map[string]map[string]bool // convID -> toolName -> true
	mcpRoutes      map[string]mcp.ToolInfo    // exposed OpenAI name -> MCP tool info
}

func NewRegistry(settings *config.Settings, mcpMgr *mcp.Manager, events EventSink) *Registry {
	bmap := make(map[string]builtinSpec, len(builtinCatalog))
	for _, spec := range builtinCatalog {
		bmap[spec.def.Name] = spec
	}
	return &Registry{
		settings:       settings,
		mcp:            mcpMgr,
		events:         events,
		builtins:       bmap,
		pending:        map[string]*pendingReq{},
		sessionAllowed: map[string]map[string]bool{},
		mcpRoutes:      map[string]mcp.ToolInfo{},
	}
}

func (r *Registry) publish(event string, payload any) {
	if r.events != nil {
		r.events.Publish(event, payload)
	}
}

// Config returns the current tool settings snapshot.
func (r *Registry) Config() Config {
	return LoadConfig(r.settings)
}

// SaveConfig persists updated tool settings and broadcasts tools.updated.
func (r *Registry) SaveConfig(cfg Config) error {
	if err := cfg.Save(r.settings); err != nil {
		return err
	}
	r.publish("tools.updated", map[string]any{
		"enabled":    cfg.Enabled,
		"tool_count": len(r.ActiveDefinitions()),
	})
	return nil
}

// MaxIterations returns the configured maximum tool-call rounds per chat turn.
func (r *Registry) MaxIterations() int {
	return r.Config().MaxIterations
}

var nonIdentRe = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

func sanitizeToolName(serverName, toolName string) string {
	s := strings.Trim(nonIdentRe.ReplaceAllString(strings.ToLower(serverName), "_"), "_")
	t := strings.Trim(nonIdentRe.ReplaceAllString(toolName, "_"), "_")
	if s == "" {
		s = "server"
	}
	if t == "" {
		t = "tool"
	}
	full := "mcp__" + s + "__" + t
	if len(full) > 64 {
		full = full[:64]
	}
	return full
}

// ActiveDefinitions returns all currently enabled built-in and MCP tools.
// When the master switch tools.enabled is off, returns an empty slice.
func (r *Registry) ActiveDefinitions() []Definition {
	cfg := r.Config()
	if !cfg.Enabled {
		return nil
	}
	var out []Definition
	used := map[string]bool{}
	for _, spec := range builtinCatalog {
		if cfg.Builtins[spec.def.Category] {
			d := spec.def
			d.OriginalName = d.Name
			out = append(out, d)
			used[d.Name] = true
		}
	}

	routes := map[string]mcp.ToolInfo{}
	if r.mcp != nil {
		for _, mt := range r.mcp.AllTools() {
			base := sanitizeToolName(mt.ServerName, mt.Name)
			name := base
			for suffix := 2; used[name]; suffix++ {
				cand := fmt.Sprintf("%s_%d", base, suffix)
				if len(cand) > 64 {
					cand = cand[:64-len(fmt.Sprintf("_%d", suffix))] + fmt.Sprintf("_%d", suffix)
				}
				name = cand
			}
			used[name] = true
			routes[name] = mt
			desc := mt.Description
			if desc == "" {
				desc = fmt.Sprintf("MCP tool %s from server %s", mt.Name, mt.ServerName)
			} else {
				desc = fmt.Sprintf("[MCP: %s] %s", mt.ServerName, desc)
			}
			out = append(out, Definition{
				Name:         name,
				OriginalName: mt.Name,
				Source:       "mcp",
				Category:     CategoryMCP,
				ServerID:     mt.ServerID,
				ServerName:   mt.ServerName,
				Description:  desc,
				Parameters:   mt.InputSchema,
				Dangerous:    !r.mcp.ServerAutoApprove(mt.ServerID),
			})
		}
	}
	r.mu.Lock()
	r.mcpRoutes = routes
	r.mu.Unlock()
	return out
}

// OpenAITools formats active tool definitions for /v1/chat/completions.
func (r *Registry) OpenAITools() []map[string]any {
	defs := r.ActiveDefinitions()
	if len(defs) == 0 {
		return nil
	}
	out := make([]map[string]any, 0, len(defs))
	for _, d := range defs {
		schema := d.Parameters
		if len(schema) == 0 {
			schema = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		out = append(out, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        d.Name,
				"description": d.Description,
				"parameters":  schema,
			},
		})
	}
	return out
}

// Catalog returns full settings, built-in category descriptors, active tools,
// and pending approval requests for the UI.
func (r *Registry) Catalog() Catalog {
	cfg := r.Config()
	active := r.ActiveDefinitions()
	if active == nil {
		active = []Definition{}
	}
	r.mu.Lock()
	pend := make([]PendingApproval, 0, len(r.pending))
	for _, p := range r.pending {
		pend = append(pend, p.info)
	}
	r.mu.Unlock()
	sort.Slice(pend, func(i, j int) bool { return pend[i].CreatedAt < pend[j].CreatedAt })

	return Catalog{
		Config:           cfg,
		BuiltinGroups:    builtinGroupsList(cfg),
		ActiveTools:      active,
		PendingApprovals: pend,
	}
}

// ResolveApproval delivers a user's Allow/Deny decision to a paused tool call.
func (r *Registry) ResolveApproval(convID, callID string, approved, allowSession bool) error {
	r.mu.Lock()
	req, ok := r.pending[callID]
	if !ok || (convID != "" && req.info.ConvID != convID) {
		r.mu.Unlock()
		return errors.New("pending tool approval not found")
	}
	delete(r.pending, callID)
	if approved && allowSession {
		if r.sessionAllowed[req.info.ConvID] == nil {
			r.sessionAllowed[req.info.ConvID] = map[string]bool{}
		}
		r.sessionAllowed[req.info.ConvID][req.info.Name] = true
	}
	r.mu.Unlock()

	select {
	case req.ch <- approvalDecision{approved: approved, allowSession: allowSession}:
	default:
	}
	return nil
}

// CancelConversation cancels any pending approval prompts for a conversation
// (called when generation stops or a conversation is deleted).
func (r *Registry) CancelConversation(convID string) {
	r.mu.Lock()
	var toCancel []*pendingReq
	for id, req := range r.pending {
		if req.info.ConvID == convID {
			toCancel = append(toCancel, req)
			delete(r.pending, id)
		}
	}
	delete(r.sessionAllowed, convID)
	r.mu.Unlock()

	for _, req := range toCancel {
		select {
		case req.ch <- approvalDecision{approved: false, canceled: true}:
		default:
		}
	}
}

func (r *Registry) needsApproval(cfg Config, convID string, def Definition) bool {
	switch cfg.ApprovalMode {
	case ApprovalAuto:
		return false
	case ApprovalAskAll:
		if r.isSessionAllowed(convID, def.Name) {
			return false
		}
		return true
	default: // ApprovalAsk
		if !def.Dangerous {
			return false
		}
		if r.isSessionAllowed(convID, def.Name) {
			return false
		}
		return true
	}
}

func (r *Registry) isSessionAllowed(convID, toolName string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.sessionAllowed[convID][toolName]
}

// Execute validates, optionally awaits user approval for, and runs one tool call.
func (r *Registry) Execute(ctx context.Context, convID, messageID, callID, name string, rawArgs json.RawMessage) ExecResult {
	start := time.Now()
	cfg := r.Config()
	if !cfg.Enabled {
		return ExecResult{
			Output:     "Tools are disabled in OpenInfer Studio settings.",
			IsError:    true,
			Status:     "error",
			DurationMS: time.Since(start).Milliseconds(),
		}
	}

	// Resolve target (built-in or MCP).
	var (
		def       Definition
		builtinFn builtinHandler
		mcpTarget *mcp.ToolInfo
		foundTool bool
	)

	if spec, ok := r.builtins[name]; ok {
		if !cfg.Builtins[spec.def.Category] {
			return ExecResult{
				Output:     fmt.Sprintf("Built-in tool %q is disabled in Settings.", name),
				IsError:    true,
				Status:     "error",
				Source:     "builtin",
				DurationMS: time.Since(start).Milliseconds(),
			}
		}
		def = spec.def
		builtinFn = spec.run
		foundTool = true
	} else {
		// Ensure route table is fresh.
		r.mu.Lock()
		mt, ok := r.mcpRoutes[name]
		r.mu.Unlock()
		if !ok {
			r.ActiveDefinitions()
			r.mu.Lock()
			mt, ok = r.mcpRoutes[name]
			r.mu.Unlock()
		}
		if ok && r.mcp != nil {
			mtCopy := mt
			mcpTarget = &mtCopy
			def = Definition{
				Name:         name,
				OriginalName: mt.Name,
				Source:       "mcp",
				Category:     CategoryMCP,
				ServerID:     mt.ServerID,
				ServerName:   mt.ServerName,
				Dangerous:    !r.mcp.ServerAutoApprove(mt.ServerID),
			}
			foundTool = true
		}
	}

	if !foundTool {
		return ExecResult{
			Output:     fmt.Sprintf("Unknown or unavailable tool %q.", name),
			IsError:    true,
			Status:     "error",
			DurationMS: time.Since(start).Milliseconds(),
		}
	}

	argStr := strings.TrimSpace(string(rawArgs))
	if argStr == "" {
		argStr = "{}"
		rawArgs = json.RawMessage(`{}`)
	}

	requiresApproval := r.needsApproval(cfg, convID, def)
	if requiresApproval {
		pInfo := PendingApproval{
			CallID:     callID,
			ConvID:     convID,
			MessageID:  messageID,
			Name:       name,
			Source:     def.Source,
			ServerName: def.ServerName,
			Arguments:  diagnostics.Redact(argStr),
			Dangerous:  def.Dangerous,
			CreatedAt:  time.Now().UTC().Format(time.RFC3339Nano),
		}
		req := &pendingReq{info: pInfo, ch: make(chan approvalDecision, 1)}
		r.mu.Lock()
		r.pending[callID] = req
		r.mu.Unlock()

		r.publish("chat.tool_call", map[string]any{
			"conv_id":           convID,
			"message_id":        messageID,
			"call_id":           callID,
			"name":              name,
			"source":            def.Source,
			"server_name":       def.ServerName,
			"arguments":         pInfo.Arguments,
			"dangerous":         def.Dangerous,
			"requires_approval": true,
			"status":            "pending_approval",
		})

		var dec approvalDecision
		select {
		case dec = <-req.ch:
		case <-ctx.Done():
			r.mu.Lock()
			delete(r.pending, callID)
			r.mu.Unlock()
			return ExecResult{
				Output:     "Tool execution canceled.",
				IsError:    true,
				Denied:     true,
				Status:     "denied",
				Source:     def.Source,
				ServerName: def.ServerName,
				DurationMS: time.Since(start).Milliseconds(),
			}
		}

		if !dec.approved {
			msg := "Tool execution was denied by the user."
			if dec.canceled {
				msg = "Tool execution was canceled."
			}
			return ExecResult{
				Output:     msg,
				IsError:    true,
				Denied:     true,
				Status:     "denied",
				Source:     def.Source,
				ServerName: def.ServerName,
				DurationMS: time.Since(start).Milliseconds(),
			}
		}
	}

	r.publish("chat.tool_call", map[string]any{
		"conv_id":           convID,
		"message_id":        messageID,
		"call_id":           callID,
		"name":              name,
		"source":            def.Source,
		"server_name":       def.ServerName,
		"arguments":         diagnostics.Redact(argStr),
		"dangerous":         def.Dangerous,
		"requires_approval": false,
		"status":            "running",
	})

	execStart := time.Now()
	var (
		output  string
		isError bool
	)
	if builtinFn != nil {
		out, err := builtinFn(ctx, cfg, rawArgs)
		if err != nil {
			isError = true
			if out != "" {
				output = out + "\nError: " + err.Error()
			} else {
				output = "Error: " + err.Error()
			}
		} else {
			output = out
		}
	} else if mcpTarget != nil {
		callCtx, cancel := context.WithTimeout(ctx, 90*time.Second)
		res, err := r.mcp.CallTool(callCtx, mcpTarget.ServerID, mcpTarget.Name, rawArgs)
		cancel()
		if err != nil {
			isError = true
			output = "MCP tool error: " + err.Error()
		} else {
			output = res.Text
			isError = res.IsError
		}
	}

	output = diagnostics.Redact(output)
	if len(output) > maxToolOutputBytes {
		output = output[:maxToolOutputBytes] + "\n... (output truncated to 64 KiB)"
	}

	status := "done"
	if isError {
		status = "error"
	}
	return ExecResult{
		Output:     output,
		IsError:    isError,
		DurationMS: time.Since(execStart).Milliseconds(),
		Status:     status,
		Source:     def.Source,
		ServerName: def.ServerName,
	}
}
