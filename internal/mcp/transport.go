package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/openinfer/openinfer-studio/internal/diagnostics"
	"github.com/openinfer/openinfer-studio/internal/processes"
)

const (
	maxRPCMessageBytes = 16 << 20 // 16 MiB cap per JSON-RPC message
	maxLogBufBytes     = 64 << 10 // 64 KiB rolling stderr/diagnostic buffer
)

type transport interface {
	Start(ctx context.Context) error
	Call(ctx context.Context, method string, params any) (json.RawMessage, error)
	Notify(ctx context.Context, method string, params any) error
	Close() error
	Logs() string
}

// ringLog stores the tail of an MCP server's stderr / transport diagnostics,
// redacting secrets on read.
type ringLog struct {
	mu  sync.Mutex
	buf []byte
}

func (r *ringLog) Write(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.buf = append(r.buf, p...)
	if len(r.buf) > maxLogBufBytes {
		r.buf = append([]byte(nil), r.buf[len(r.buf)-maxLogBufBytes:]...)
	}
	return len(p), nil
}

func (r *ringLog) AppendLine(msg string) {
	_, _ = r.Write([]byte(time.Now().UTC().Format(time.RFC3339) + " " + msg + "\n"))
}

func (r *ringLog) String() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return diagnostics.Redact(string(r.buf))
}

// ---- stdio transport ----

type stdioTransport struct {
	name     string
	command  string
	args     []string
	cwd      string
	env      map[string]string
	onNotify func(method string)

	logs ringLog

	mu       sync.Mutex
	handle   *processes.Handle
	waitOnce sync.Once
	stdin    io.WriteCloser
	stdout   io.ReadCloser
	writeMu  sync.Mutex
	pending  map[string]chan rpcResponse
	closed   bool
	closeErr error
	nextID   atomic.Int64
	done     chan struct{}
}

func (t *stdioTransport) waitHandle(h *processes.Handle) {
	if h == nil {
		return
	}
	t.waitOnce.Do(func() {
		_, _ = h.Wait()
	})
}

func newStdioTransport(name, command string, args []string, cwd string, env map[string]string, onNotify func(string)) *stdioTransport {
	return &stdioTransport{
		name:     name,
		command:  command,
		args:     append([]string(nil), args...),
		cwd:      cwd,
		env:      env,
		onNotify: onNotify,
		pending:  map[string]chan rpcResponse{},
		done:     make(chan struct{}),
	}
}

func resolveExecutable(cmd string) (string, error) {
	cmd = strings.TrimSpace(cmd)
	if cmd == "" {
		return "", errors.New("empty command")
	}
	if strings.ContainsAny(cmd, "\x00\n\r") {
		return "", errors.New("invalid characters in command")
	}
	if filepath.IsAbs(cmd) {
		return cmd, nil
	}
	// Resolve via PATH without invoking a shell.
	resolved, err := exec.LookPath(cmd)
	if err != nil {
		return "", fmt.Errorf("command %q not found in PATH: %w", cmd, err)
	}
	return resolved, nil
}

func (t *stdioTransport) Start(ctx context.Context) error {
	exe, err := resolveExecutable(t.command)
	if err != nil {
		t.logs.AppendLine("start error: " + err.Error())
		return err
	}
	spec := processes.Spec{
		Exe:     exe,
		Args:    t.args,
		Dir:     t.cwd,
		Env:     t.env,
		LogName: "mcp-" + t.name,
	}
	h, stdin, stdout, err := processes.StartPiped(spec, &t.logs)
	if err != nil {
		t.logs.AppendLine("spawn error: " + err.Error())
		return err
	}
	t.mu.Lock()
	t.handle = h
	t.stdin = stdin
	t.stdout = stdout
	t.mu.Unlock()

	t.logs.AppendLine("started stdio process: " + exe)
	go t.readLoop()
	return nil
}

func (t *stdioTransport) readLoop() {
	defer close(t.done)
	br := bufio.NewReaderSize(t.stdout, 64<<10)
	for {
		line, err := readBoundedLine(br, maxRPCMessageBytes)
		if len(line) > 0 {
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) > 0 {
				var msg rpcResponse
				if jerr := json.Unmarshal(trimmed, &msg); jerr != nil {
					// Some servers emit stray stdout banner lines; record in logs instead of crashing.
					t.logs.AppendLine("non-json stdout: " + string(trimmed))
				} else if len(msg.ID) > 0 && string(msg.ID) != "null" {
					key := normalizeRPCID(msg.ID)
					t.mu.Lock()
					ch := t.pending[key]
					delete(t.pending, key)
					t.mu.Unlock()
					if ch != nil {
						ch <- msg
					}
				} else if msg.Method != "" && t.onNotify != nil {
					go t.onNotify(msg.Method)
				}
			}
		}
		if err != nil {
			if !errors.Is(err, io.EOF) {
				t.logs.AppendLine("stdout read ended: " + err.Error())
			}
			t.mu.Lock()
			h := t.handle
			t.mu.Unlock()
			go t.waitHandle(h)
			t.failAllPending(fmt.Errorf("mcp stdio stream closed: %w", err))
			return
		}
	}
}

func readBoundedLine(r *bufio.Reader, limit int) ([]byte, error) {
	var out []byte
	for {
		frag, isPrefix, err := r.ReadLine()
		if len(frag) > 0 {
			if len(out)+len(frag) > limit {
				return nil, fmt.Errorf("JSON-RPC frame exceeds %d byte limit", limit)
			}
			out = append(out, frag...)
		}
		if err != nil {
			return out, err
		}
		if !isPrefix {
			return out, nil
		}
	}
}

func normalizeRPCID(raw json.RawMessage) string {
	s := strings.TrimSpace(string(raw))
	if unq, err := strconv.Unquote(s); err == nil {
		return unq
	}
	return s
}

func (t *stdioTransport) failAllPending(err error) {
	t.mu.Lock()
	t.closed = true
	if t.closeErr == nil {
		t.closeErr = err
	}
	pending := t.pending
	t.pending = map[string]chan rpcResponse{}
	t.mu.Unlock()
	for _, ch := range pending {
		ch <- rpcResponse{Error: &rpcError{Code: -32000, Message: err.Error()}}
	}
}

func (t *stdioTransport) Call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	id := t.nextID.Add(1)
	key := strconv.FormatInt(id, 10)
	ch := make(chan rpcResponse, 1)

	t.mu.Lock()
	if t.closed || t.stdin == nil {
		err := t.closeErr
		t.mu.Unlock()
		if err == nil {
			err = errors.New("mcp stdio transport is closed")
		}
		return nil, err
	}
	t.pending[key] = ch
	t.mu.Unlock()

	payload, err := json.Marshal(rpcRequest{
		JSONRPC: "2.0",
		ID:      id,
		Method:  method,
		Params:  params,
	})
	if err != nil {
		t.removePending(key)
		return nil, err
	}
	payload = append(payload, '\n')

	t.writeMu.Lock()
	_, werr := t.stdin.Write(payload)
	t.writeMu.Unlock()
	if werr != nil {
		t.removePending(key)
		return nil, fmt.Errorf("writing JSON-RPC %s: %w", method, werr)
	}

	select {
	case resp := <-ch:
		if resp.Error != nil {
			return nil, fmt.Errorf("mcp error (%d): %s", resp.Error.Code, resp.Error.Message)
		}
		return resp.Result, nil
	case <-ctx.Done():
		t.removePending(key)
		return nil, ctx.Err()
	}
}

func (t *stdioTransport) removePending(key string) {
	t.mu.Lock()
	delete(t.pending, key)
	t.mu.Unlock()
}

func (t *stdioTransport) Notify(ctx context.Context, method string, params any) error {
	t.mu.Lock()
	closed := t.closed || t.stdin == nil
	t.mu.Unlock()
	if closed {
		return errors.New("mcp stdio transport is closed")
	}
	payload, err := json.Marshal(rpcNotification{
		JSONRPC: "2.0",
		Method:  method,
		Params:  params,
	})
	if err != nil {
		return err
	}
	payload = append(payload, '\n')
	t.writeMu.Lock()
	_, err = t.stdin.Write(payload)
	t.writeMu.Unlock()
	return err
}

func (t *stdioTransport) Close() error {
	t.mu.Lock()
	h := t.handle
	stdin := t.stdin
	stdout := t.stdout
	t.closed = true
	t.mu.Unlock()

	if stdin != nil {
		_ = stdin.Close()
	}
	if h != nil {
		_ = h.Signal()
		waitCh := make(chan struct{})
		go func() {
			t.waitHandle(h)
			close(waitCh)
		}()
		select {
		case <-waitCh:
		case <-time.After(1500 * time.Millisecond):
			_ = h.KillTree()
			<-waitCh
		}
	}
	if stdout != nil {
		_ = stdout.Close()
	}
	t.failAllPending(errors.New("mcp server disconnected"))
	return nil
}

func (t *stdioTransport) Logs() string { return t.logs.String() }

// ---- Streamable HTTP + legacy SSE fallback transport ----

type httpTransport struct {
	endpoint string
	headers  map[string]string
	client   *http.Client
	onNotify func(method string)

	logs ringLog

	mu        sync.Mutex
	sessionID string
	protoVer  string
	nextID    atomic.Int64

	// Legacy HTTP+SSE fallback state (for 2024-11-05 servers).
	legacyMode     bool
	legacyPostURL  string
	legacyCancel   context.CancelFunc
	legacyPending  map[string]chan rpcResponse
	legacyClosed   bool
	legacyCloseErr error
}

func newHTTPTransport(endpoint string, headers map[string]string, onNotify func(string)) *httpTransport {
	return &httpTransport{
		endpoint:      strings.TrimSpace(endpoint),
		headers:       headers,
		client:        &http.Client{Timeout: 0},
		onNotify:      onNotify,
		legacyPending: map[string]chan rpcResponse{},
	}
}

func (t *httpTransport) Start(ctx context.Context) error {
	u, err := url.Parse(t.endpoint)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("invalid MCP HTTP URL %q (must be http:// or https://)", t.endpoint)
	}
	t.logs.AppendLine("configured HTTP MCP endpoint: " + u.Scheme + "://" + u.Host + u.Path)
	return nil
}

func (t *httpTransport) setProtocolVersion(v string) {
	t.mu.Lock()
	t.protoVer = v
	t.mu.Unlock()
}

func (t *httpTransport) applyHeaders(req *http.Request, accept string) {
	req.Header.Set("Accept", accept)
	t.mu.Lock()
	sid := t.sessionID
	ver := t.protoVer
	t.mu.Unlock()
	if sid != "" {
		req.Header.Set("Mcp-Session-Id", sid)
	}
	if ver != "" {
		req.Header.Set("MCP-Protocol-Version", ver)
	}
	for k, v := range t.headers {
		if strings.TrimSpace(k) != "" {
			req.Header.Set(k, v)
		}
	}
}

func (t *httpTransport) Call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	t.mu.Lock()
	legacy := t.legacyMode
	t.mu.Unlock()
	if legacy {
		return t.callLegacySSE(ctx, method, params)
	}

	id := t.nextID.Add(1)
	idKey := strconv.FormatInt(id, 10)
	body, err := json.Marshal(rpcRequest{
		JSONRPC: "2.0",
		ID:      id,
		Method:  method,
		Params:  params,
	})
	if err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, t.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	t.applyHeaders(req, "application/json, text/event-stream")

	resp, err := t.client.Do(req)
	if err != nil {
		t.logs.AppendLine("http POST error: " + err.Error())
		return nil, fmt.Errorf("mcp HTTP request failed: %w", err)
	}
	defer resp.Body.Close()

	// Fallback for legacy 2024-11-05 HTTP+SSE servers that reject POST on the SSE URL.
	if method == "initialize" && (resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotFound) {
		t.logs.AppendLine(fmt.Sprintf("POST returned %d on initialize; trying legacy SSE handshake", resp.StatusCode))
		if err := t.startLegacySSE(ctx); err == nil {
			return t.callLegacySSE(ctx, method, params)
		}
	}

	if sid := strings.TrimSpace(resp.Header.Get("Mcp-Session-Id")); sid != "" {
		t.mu.Lock()
		t.sessionID = sid
		t.mu.Unlock()
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		msg := strings.TrimSpace(string(b))
		t.logs.AppendLine(fmt.Sprintf("http %d: %s", resp.StatusCode, msg))
		return nil, fmt.Errorf("mcp server returned HTTP %d: %s", resp.StatusCode, msg)
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "text/event-stream") {
		return t.readStreamableSSEResponse(resp.Body, idKey)
	}

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxRPCMessageBytes))
	if err != nil {
		return nil, err
	}
	var rpc rpcResponse
	if err := json.Unmarshal(raw, &rpc); err != nil {
		return nil, fmt.Errorf("invalid JSON-RPC response: %w", err)
	}
	if rpc.Error != nil {
		return nil, fmt.Errorf("mcp error (%d): %s", rpc.Error.Code, rpc.Error.Message)
	}
	return rpc.Result, nil
}

func (t *httpTransport) readStreamableSSEResponse(r io.Reader, wantID string) (json.RawMessage, error) {
	br := bufio.NewReaderSize(r, 64<<10)
	var dataLines []string
	flush := func() (json.RawMessage, bool, error) {
		if len(dataLines) == 0 {
			return nil, false, nil
		}
		payload := strings.Join(dataLines, "\n")
		dataLines = dataLines[:0]
		var msg rpcResponse
		if err := json.Unmarshal([]byte(payload), &msg); err != nil {
			return nil, false, nil
		}
		if len(msg.ID) > 0 && normalizeRPCID(msg.ID) == wantID {
			if msg.Error != nil {
				return nil, true, fmt.Errorf("mcp error (%d): %s", msg.Error.Code, msg.Error.Message)
			}
			return msg.Result, true, nil
		}
		if msg.Method != "" && t.onNotify != nil {
			go t.onNotify(msg.Method)
		}
		return nil, false, nil
	}

	for {
		lineBytes, err := readBoundedLine(br, maxRPCMessageBytes)
		line := string(lineBytes)
		if line == "" {
			if res, matched, ferr := flush(); matched || ferr != nil {
				return res, ferr
			}
		} else if strings.HasPrefix(line, "data:") {
			dataLines = append(dataLines, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
		if err != nil {
			if res, matched, ferr := flush(); matched || ferr != nil {
				return res, ferr
			}
			if errors.Is(err, io.EOF) {
				return nil, errors.New("SSE stream ended before matching JSON-RPC response")
			}
			return nil, err
		}
	}
}

func (t *httpTransport) startLegacySSE(ctx context.Context) error {
	sseCtx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(sseCtx, http.MethodGet, t.endpoint, nil)
	if err != nil {
		cancel()
		return err
	}
	t.applyHeaders(req, "text/event-stream")
	resp, err := t.client.Do(req)
	if err != nil {
		cancel()
		return err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		cancel()
		return fmt.Errorf("legacy SSE GET returned HTTP %d", resp.StatusCode)
	}

	epCh := make(chan string, 1)
	errCh := make(chan error, 1)
	go t.legacyReadLoop(resp.Body, epCh, errCh)

	select {
	case ep := <-epCh:
		base, err := url.Parse(t.endpoint)
		if err != nil {
			cancel()
			return err
		}
		rel, err := url.Parse(strings.TrimSpace(ep))
		if err != nil {
			cancel()
			return err
		}
		resolved := base.ResolveReference(rel).String()
		t.mu.Lock()
		t.legacyMode = true
		t.legacyPostURL = resolved
		t.legacyCancel = cancel
		t.mu.Unlock()
		t.logs.AppendLine("connected legacy SSE endpoint")
		return nil
	case err := <-errCh:
		cancel()
		return err
	case <-ctx.Done():
		cancel()
		return ctx.Err()
	}
}

func (t *httpTransport) legacyReadLoop(body io.ReadCloser, epCh chan<- string, errCh chan<- error) {
	defer body.Close()
	br := bufio.NewReaderSize(body, 64<<10)
	var eventName string
	var dataLines []string
	sentEP := false

	dispatch := func() {
		if len(dataLines) == 0 {
			eventName = ""
			return
		}
		data := strings.Join(dataLines, "\n")
		ev := eventName
		eventName = ""
		dataLines = dataLines[:0]

		if ev == "endpoint" && !sentEP {
			sentEP = true
			epCh <- data
			return
		}
		var msg rpcResponse
		if json.Unmarshal([]byte(data), &msg) == nil {
			if len(msg.ID) > 0 && string(msg.ID) != "null" {
				key := normalizeRPCID(msg.ID)
				t.mu.Lock()
				ch := t.legacyPending[key]
				delete(t.legacyPending, key)
				t.mu.Unlock()
				if ch != nil {
					ch <- msg
				}
			} else if msg.Method != "" && t.onNotify != nil {
				go t.onNotify(msg.Method)
			}
		}
	}

	for {
		lineBytes, err := readBoundedLine(br, maxRPCMessageBytes)
		line := string(lineBytes)
		if line == "" {
			dispatch()
		} else if strings.HasPrefix(line, "event:") {
			eventName = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
		} else if strings.HasPrefix(line, "data:") {
			dataLines = append(dataLines, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
		if err != nil {
			dispatch()
			if !sentEP {
				errCh <- fmt.Errorf("legacy SSE closed before endpoint event: %w", err)
			}
			t.mu.Lock()
			t.legacyClosed = true
			t.legacyCloseErr = err
			pend := t.legacyPending
			t.legacyPending = map[string]chan rpcResponse{}
			t.mu.Unlock()
			for _, ch := range pend {
				ch <- rpcResponse{Error: &rpcError{Code: -32000, Message: "SSE stream closed"}}
			}
			return
		}
	}
}

func (t *httpTransport) callLegacySSE(ctx context.Context, method string, params any) (json.RawMessage, error) {
	id := t.nextID.Add(1)
	key := strconv.FormatInt(id, 10)
	ch := make(chan rpcResponse, 1)

	t.mu.Lock()
	if t.legacyClosed || t.legacyPostURL == "" {
		t.mu.Unlock()
		return nil, errors.New("legacy SSE session closed")
	}
	postURL := t.legacyPostURL
	t.legacyPending[key] = ch
	t.mu.Unlock()

	body, err := json.Marshal(rpcRequest{JSONRPC: "2.0", ID: id, Method: method, Params: params})
	if err != nil {
		t.mu.Lock()
		delete(t.legacyPending, key)
		t.mu.Unlock()
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, postURL, bytes.NewReader(body))
	if err != nil {
		t.mu.Lock()
		delete(t.legacyPending, key)
		t.mu.Unlock()
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	t.applyHeaders(req, "application/json, text/event-stream")
	resp, err := t.client.Do(req)
	if err != nil {
		t.mu.Lock()
		delete(t.legacyPending, key)
		t.mu.Unlock()
		return nil, err
	}
	resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		t.mu.Lock()
		delete(t.legacyPending, key)
		t.mu.Unlock()
		return nil, fmt.Errorf("legacy SSE POST returned HTTP %d", resp.StatusCode)
	}

	select {
	case msg := <-ch:
		if msg.Error != nil {
			return nil, fmt.Errorf("mcp error (%d): %s", msg.Error.Code, msg.Error.Message)
		}
		return msg.Result, nil
	case <-ctx.Done():
		t.mu.Lock()
		delete(t.legacyPending, key)
		t.mu.Unlock()
		return nil, ctx.Err()
	}
}

func (t *httpTransport) Notify(ctx context.Context, method string, params any) error {
	target := t.endpoint
	t.mu.Lock()
	if t.legacyMode && t.legacyPostURL != "" {
		target = t.legacyPostURL
	}
	t.mu.Unlock()

	body, err := json.Marshal(rpcNotification{JSONRPC: "2.0", Method: method, Params: params})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	t.applyHeaders(req, "application/json, text/event-stream")
	resp, err := t.client.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	return nil
}

func (t *httpTransport) Close() error {
	t.mu.Lock()
	sid := t.sessionID
	cancel := t.legacyCancel
	t.legacyCancel = nil
	t.legacyClosed = true
	t.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	if sid != "" {
		ctx, c := context.WithTimeout(context.Background(), 2*time.Second)
		defer c()
		if req, err := http.NewRequestWithContext(ctx, http.MethodDelete, t.endpoint, nil); err == nil {
			t.applyHeaders(req, "application/json")
			if resp, err := t.client.Do(req); err == nil {
				resp.Body.Close()
			}
		}
	}
	return nil
}

func (t *httpTransport) Logs() string { return t.logs.String() }
