package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

type captureSink struct {
	mu     sync.Mutex
	events []struct {
		name    string
		payload any
	}
	doneCh chan TokenEvent
}

func newCaptureSink() *captureSink {
	return &captureSink{doneCh: make(chan TokenEvent, 4)}
}

func (c *captureSink) Publish(event string, payload any) {
	c.mu.Lock()
	c.events = append(c.events, struct {
		name    string
		payload any
	}{name: event, payload: payload})
	c.mu.Unlock()
	if event == "chat.token" {
		if te, ok := payload.(TokenEvent); ok && te.Done {
			c.doneCh <- te
		}
	}
}

type staticEP struct{ url string }

func (e staticEP) EndpointFor(string) (Endpoint, error) {
	return Endpoint{URL: e.url, APIKey: "test-key", Alias: "fake-model"}, nil
}
func (e staticEP) Touch(string) {}

type fakeToolExecutor struct {
	mu      sync.Mutex
	calls   []string
	args    []string
	tools   []map[string]any
	maxIter int
}

func (f *fakeToolExecutor) OpenAITools() []map[string]any { return f.tools }
func (f *fakeToolExecutor) MaxIterations() int            { return f.maxIter }
func (f *fakeToolExecutor) CancelConversation(string)     {}
func (f *fakeToolExecutor) Execute(ctx context.Context, convID, messageID, callID, name string, rawArgs json.RawMessage) ToolExecResult {
	f.mu.Lock()
	f.calls = append(f.calls, name)
	f.args = append(f.args, string(rawArgs))
	f.mu.Unlock()
	return ToolExecResult{
		Output:     "result:42",
		Status:     "done",
		Source:     "builtin",
		DurationMS: 5,
	}
}

func TestStreamingToolCallLoop(t *testing.T) {
	var (
		mu       sync.Mutex
		reqCount int
		sawTools bool
		sawRole  bool
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Tools    []any `json:"tools"`
			Messages []struct {
				Role       string     `json:"role"`
				Content    any        `json:"content"`
				ToolCalls  []ToolCall `json:"tool_calls"`
				ToolCallID string     `json:"tool_call_id"`
				Name       string     `json:"name"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		reqCount++
		turn := reqCount
		if len(body.Tools) > 0 {
			sawTools = true
		}
		for _, m := range body.Messages {
			if m.Role == "tool" && m.ToolCallID == "call_1" && m.Content == "result:42" {
				sawRole = true
			}
		}
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		if turn == 1 {
			// Stream chunked tool_calls fragments across multiple SSE lines.
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":"}}]}}]}`)
			fmt.Fprintln(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"/tmp/a.txt\"}"}}]},"finish_reason":"tool_calls"}]}`)
			fmt.Fprintln(w, `data: [DONE]`)
			return
		}
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"The answer is 42."},"finish_reason":"stop"}]}`)
		fmt.Fprintln(w, `data: [DONE]`)
	}))
	defer srv.Close()

	s := testService(t)
	sink := newCaptureSink()
	s.events = sink
	s.eps = staticEP{url: srv.URL}
	te := &fakeToolExecutor{
		maxIter: 4,
		tools: []map[string]any{
			{"type": "function", "function": map[string]any{"name": "read_file", "parameters": map[string]any{"type": "object"}}},
		},
	}
	s.SetTools(te)

	conv, err := s.CreateConversation("m1", "Tools test", "Be concise.")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Generate(context.Background(), conv.ID, "", "Read /tmp/a.txt", GenParams{}, nil); err != nil {
		t.Fatalf("Generate failed: %v", err)
	}

	select {
	case teEv := <-sink.doneCh:
		if teEv.Error != "" {
			t.Fatalf("generation failed: %s", teEv.Error)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for tool-call turn completion")
	}

	if reqCount != 2 || !sawTools || !sawRole {
		t.Fatalf("reqCount=%d sawTools=%v sawToolRole=%v", reqCount, sawTools, sawRole)
	}
	if len(te.calls) != 1 || te.calls[0] != "read_file" || te.args[0] != `{"path":"/tmp/a.txt"}` {
		t.Fatalf("unexpected tool calls: %v %v", te.calls, te.args)
	}

	msgs, err := s.Messages(conv.ID)
	if err != nil {
		t.Fatal(err)
	}
	// Chain should be: user -> assistant(tool_calls) -> tool -> assistant(final)
	if len(msgs) != 4 {
		t.Fatalf("want 4 messages, got %d: %+v", len(msgs), msgs)
	}
	if msgs[1].Role != "assistant" || len(msgs[1].ToolCalls) != 1 || msgs[1].ToolCalls[0].ID != "call_1" {
		t.Fatalf("assistant tool_calls message wrong: %+v", msgs[1])
	}
	if msgs[2].Role != "tool" || msgs[2].ToolCallID != "call_1" || msgs[2].Content != "result:42" {
		t.Fatalf("tool message wrong: %+v", msgs[2])
	}
	if msgs[3].Role != "assistant" || msgs[3].Content != "The answer is 42." {
		t.Fatalf("final assistant message wrong: %+v", msgs[3])
	}
}

func TestJinjaRequiredErrorHintAndPerChatToolsDisable(t *testing.T) {
	var sawTools bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if _, ok := body["tools"]; ok {
			sawTools = true
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"message":"tools require --jinja flag"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, `data: {"choices":[{"delta":{"content":"plain reply"},"finish_reason":"stop"}]}`)
		fmt.Fprintln(w, `data: [DONE]`)
	}))
	defer srv.Close()

	s := testService(t)
	sink := newCaptureSink()
	s.events = sink
	s.eps = staticEP{url: srv.URL}
	s.SetTools(&fakeToolExecutor{
		maxIter: 2,
		tools:   []map[string]any{{"type": "function", "function": map[string]any{"name": "t"}}},
	})

	conv, _ := s.CreateConversation("m1", "Jinja hint", "")
	_, _ = s.Generate(context.Background(), conv.ID, "", "hi", GenParams{}, nil)
	ev := <-sink.doneCh
	if !sawTools || !strings.Contains(ev.Error, "reload the model with Jinja enabled") {
		t.Fatalf("expected helpful jinja error, got %q", ev.Error)
	}

	// Disabling tools per-chat omits tools from the request and succeeds.
	sawTools = false
	off := false
	_, _ = s.Generate(context.Background(), conv.ID, "", "hi again", GenParams{ToolsEnabled: &off}, nil)
	ev2 := <-sink.doneCh
	if ev2.Error != "" || sawTools {
		t.Fatalf("per-chat tools disable failed: err=%q sawTools=%v", ev2.Error, sawTools)
	}
}
