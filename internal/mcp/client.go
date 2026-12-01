package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/openinfer/openinfer-studio/internal/version"
)

// Client speaks the MCP protocol over a single transport.
type Client struct {
	serverID   string
	serverName string
	tr         transport

	protoVer   string
	serverInfo *Implementation
}

func newClient(serverID, serverName string, tr transport) *Client {
	return &Client{serverID: serverID, serverName: serverName, tr: tr}
}

// Connect starts the underlying transport and completes the MCP initialize handshake.
func (c *Client) Connect(ctx context.Context) error {
	if err := c.tr.Start(ctx); err != nil {
		return err
	}
	res, err := c.tr.Call(ctx, "initialize", map[string]any{
		"protocolVersion": ProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo": Implementation{
			Name:    "OpenInfer Studio",
			Version: version.Version(),
		},
	})
	if err != nil {
		_ = c.tr.Close()
		return fmt.Errorf("initialize failed: %w", err)
	}
	var initRes struct {
		ProtocolVersion string          `json:"protocolVersion"`
		ServerInfo      *Implementation `json:"serverInfo"`
	}
	if err := json.Unmarshal(res, &initRes); err != nil {
		_ = c.tr.Close()
		return fmt.Errorf("parsing initialize result: %w", err)
	}
	c.protoVer = initRes.ProtocolVersion
	if c.protoVer == "" {
		c.protoVer = ProtocolVersion
	}
	c.serverInfo = initRes.ServerInfo
	if ht, ok := c.tr.(*httpTransport); ok {
		ht.setProtocolVersion(c.protoVer)
	}
	// Best-effort initialized notification; some servers ignore or return 202.
	_ = c.tr.Notify(ctx, "notifications/initialized", map[string]any{})
	return nil
}

// ListTools fetches all tools exposed by the server, following pagination cursors.
func (c *Client) ListTools(ctx context.Context) ([]ToolInfo, error) {
	var all []ToolInfo
	cursor := ""
	for page := 0; page < 50; page++ {
		params := map[string]any{}
		if cursor != "" {
			params["cursor"] = cursor
		}
		res, err := c.tr.Call(ctx, "tools/list", params)
		if err != nil {
			return nil, fmt.Errorf("tools/list failed: %w", err)
		}
		var out struct {
			Tools []struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				InputSchema json.RawMessage `json:"inputSchema"`
			} `json:"tools"`
			NextCursor string `json:"nextCursor"`
		}
		if err := json.Unmarshal(res, &out); err != nil {
			return nil, fmt.Errorf("parsing tools/list: %w", err)
		}
		for _, t := range out.Tools {
			schema := t.InputSchema
			if len(schema) == 0 || string(schema) == "null" {
				schema = json.RawMessage(`{"type":"object","properties":{}}`)
			}
			all = append(all, ToolInfo{
				ServerID:    c.serverID,
				ServerName:  c.serverName,
				Name:        t.Name,
				Description: t.Description,
				InputSchema: schema,
			})
		}
		if out.NextCursor == "" || out.NextCursor == cursor {
			break
		}
		cursor = out.NextCursor
	}
	return all, nil
}

// CallTool invokes a named tool with JSON arguments and flattens MCP content blocks.
func (c *Client) CallTool(ctx context.Context, name string, args json.RawMessage) (*CallResult, error) {
	var argObj any = map[string]any{}
	if len(args) > 0 && string(args) != "null" {
		if err := json.Unmarshal(args, &argObj); err != nil {
			return nil, fmt.Errorf("invalid tool arguments JSON: %w", err)
		}
	}
	res, err := c.tr.Call(ctx, "tools/call", map[string]any{
		"name":      name,
		"arguments": argObj,
	})
	if err != nil {
		return nil, err
	}
	var out struct {
		Content []ContentBlock `json:"content"`
		IsError bool           `json:"isError"`
	}
	if err := json.Unmarshal(res, &out); err != nil {
		return nil, fmt.Errorf("parsing tools/call result: %w", err)
	}
	var parts []string
	for _, blk := range out.Content {
		switch blk.Type {
		case "text":
			if blk.Text != "" {
				parts = append(parts, blk.Text)
			}
		case "resource":
			if blk.Resource != nil {
				if blk.Resource.Text != "" {
					if blk.Resource.URI != "" {
						parts = append(parts, fmt.Sprintf("[%s]\n%s", blk.Resource.URI, blk.Resource.Text))
					} else {
						parts = append(parts, blk.Resource.Text)
					}
				} else if blk.Resource.URI != "" {
					parts = append(parts, fmt.Sprintf("[resource: %s (%s)]", blk.Resource.URI, blk.Resource.MimeType))
				}
			}
		case "image":
			parts = append(parts, fmt.Sprintf("[image content: %s, %d bytes base64]", blk.MimeType, len(blk.Data)))
		default:
			if blk.Text != "" {
				parts = append(parts, blk.Text)
			}
		}
	}
	text := strings.Join(parts, "\n")
	if text == "" && len(res) > 0 {
		text = string(res)
	}
	return &CallResult{
		Content: out.Content,
		Text:    text,
		IsError: out.IsError,
	}, nil
}

func (c *Client) Logs() string { return c.tr.Logs() }
func (c *Client) Close() error { return c.tr.Close() }
