package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/openinfer/openinfer-studio/internal/config"
	"github.com/openinfer/openinfer-studio/internal/database"
	"github.com/openinfer/openinfer-studio/migrations"
)

func newTestRegistry(t *testing.T) (*Registry, *config.Settings) {
	t.Helper()
	db, err := database.Open(t.TempDir(), migrations.FS)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	settings := config.NewSettings(db.DB)
	return NewRegistry(settings, nil, nil), settings
}

func TestDefaultsAreDisabled(t *testing.T) {
	reg, _ := newTestRegistry(t)
	cfg := reg.Config()
	if cfg.Enabled {
		t.Fatal("tools must be disabled by default")
	}
	for cat, on := range cfg.Builtins {
		if on {
			t.Fatalf("builtin category %q must be disabled by default", cat)
		}
	}
	if defs := reg.ActiveDefinitions(); len(defs) != 0 {
		t.Fatalf("want 0 active tools when disabled, got %d", len(defs))
	}
}

func TestFilesystemToolsAndSandbox(t *testing.T) {
	reg, _ := newTestRegistry(t)
	root := t.TempDir()
	outside := t.TempDir()
	outsideFile := filepath.Join(outside, "secret.txt")
	if err := os.WriteFile(outsideFile, []byte("outside"), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := reg.SaveConfig(Config{
		Enabled:           true,
		ApprovalMode:      ApprovalAuto,
		AllowedRoots:      []string{root},
		CommandTimeoutSec: 15,
		MaxIterations:     5,
		Builtins: map[string]bool{
			CategoryFSRead:  true,
			CategoryFSWrite: true,
		},
	}); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	target := filepath.Join(root, "sub", "hello.txt")

	// Write file inside root.
	args, _ := json.Marshal(map[string]any{"path": target, "content": "line one\nline two\n"})
	res := reg.Execute(ctx, "c1", "m1", "call1", "write_file", args)
	if res.IsError {
		t.Fatalf("write_file failed: %s", res.Output)
	}

	// Read file with line range.
	args, _ = json.Marshal(map[string]any{"path": target, "start_line": 2, "end_line": 2})
	res = reg.Execute(ctx, "c1", "m1", "call2", "read_file", args)
	if res.IsError || !strings.Contains(res.Output, "2: line two") || strings.Contains(res.Output, "line one") {
		t.Fatalf("unexpected read_file output: %+v", res)
	}

	// Edit file.
	args, _ = json.Marshal(map[string]any{"path": target, "old_text": "line two", "new_text": "line TWO"})
	res = reg.Execute(ctx, "c1", "m1", "call3", "edit_file", args)
	if res.IsError {
		t.Fatalf("edit_file failed: %s", res.Output)
	}

	// Search text.
	args, _ = json.Marshal(map[string]any{"path": root, "query": "TWO"})
	res = reg.Execute(ctx, "c1", "m1", "call4", "search_text", args)
	if res.IsError || !strings.Contains(res.Output, "hello.txt:2:") {
		t.Fatalf("unexpected search_text output: %+v", res)
	}

	// Outside root must be rejected.
	args, _ = json.Marshal(map[string]any{"path": outsideFile})
	res = reg.Execute(ctx, "c1", "m1", "call5", "read_file", args)
	if !res.IsError || !strings.Contains(res.Output, "outside configured allowed directories") {
		t.Fatalf("expected sandbox rejection, got: %+v", res)
	}

	// Symlink escape must be rejected.
	if runtime.GOOS != "windows" {
		linkPath := filepath.Join(root, "escape.txt")
		if err := os.Symlink(outsideFile, linkPath); err == nil {
			args, _ = json.Marshal(map[string]any{"path": linkPath})
			res = reg.Execute(ctx, "c1", "m1", "call6", "read_file", args)
			if !res.IsError || !strings.Contains(res.Output, "outside configured allowed directories") {
				t.Fatalf("expected symlink escape rejection, got: %+v", res)
			}
		}
	}
}

func TestRunCommandAndSystemGuards(t *testing.T) {
	reg, _ := newTestRegistry(t)
	if err := reg.SaveConfig(Config{
		Enabled:           true,
		ApprovalMode:      ApprovalAuto,
		CommandTimeoutSec: 15,
		MaxIterations:     5,
		Builtins: map[string]bool{
			CategoryRunCommand: true,
			CategorySystemInfo: true,
			CategoryWebFetch:   true,
		},
	}); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	// Run argv command without shell (go version is guaranteed present in go test).
	args, _ := json.Marshal(map[string]any{"program": "go", "args": []string{"version"}})
	res := reg.Execute(ctx, "c1", "m1", "cmd1", "run_command", args)
	if res.IsError || !strings.Contains(res.Output, "go version") {
		t.Fatalf("run_command failed: %+v", res)
	}

	// read_env_var blocks secret-looking variables.
	t.Setenv("OPENINFER_SAFE_VAR", "hello-safe")
	t.Setenv("MY_SECRET_TOKEN", "do-not-leak")
	args, _ = json.Marshal(map[string]any{"name": "OPENINFER_SAFE_VAR"})
	res = reg.Execute(ctx, "c1", "m1", "env1", "read_env_var", args)
	if res.IsError || !strings.Contains(res.Output, "hello-safe") {
		t.Fatalf("read_env_var safe failed: %+v", res)
	}
	args, _ = json.Marshal(map[string]any{"name": "MY_SECRET_TOKEN"})
	res = reg.Execute(ctx, "c1", "m1", "env2", "read_env_var", args)
	if !res.IsError || strings.Contains(res.Output, "do-not-leak") {
		t.Fatalf("read_env_var failed to block secret: %+v", res)
	}

	// fetch_url blocks loopback & localhost.
	for _, blocked := range []string{"http://127.0.0.1:1235/v1/models", "http://localhost:8080/"} {
		args, _ = json.Marshal(map[string]any{"url": blocked})
		res = reg.Execute(ctx, "c1", "m1", "fetch1", "fetch_url", args)
		if !res.IsError || !strings.Contains(res.Output, "blocked") {
			t.Fatalf("fetch_url failed to block %s: %+v", blocked, res)
		}
	}
}

func TestApprovalGateFlow(t *testing.T) {
	reg, _ := newTestRegistry(t)
	root := t.TempDir()
	if err := reg.SaveConfig(Config{
		Enabled:           true,
		ApprovalMode:      ApprovalAsk,
		AllowedRoots:      []string{root},
		CommandTimeoutSec: 15,
		MaxIterations:     5,
		Builtins: map[string]bool{
			CategoryFSRead:  true,
			CategoryFSWrite: true,
		},
	}); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	target := filepath.Join(root, "note.txt")
	writeArgs, _ := json.Marshal(map[string]any{"path": target, "content": "approved!"})

	// 1) Deny first attempt.
	done := make(chan ExecResult, 1)
	go func() {
		done <- reg.Execute(ctx, "conv-a", "m1", "call-deny", "write_file", writeArgs)
	}()
	deadline := time.Now().Add(2 * time.Second)
	for len(reg.Catalog().PendingApprovals) == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if err := reg.ResolveApproval("conv-a", "call-deny", false, false); err != nil {
		t.Fatalf("ResolveApproval deny failed: %v", err)
	}
	res := <-done
	if !res.Denied || res.Status != "denied" {
		t.Fatalf("expected denied result, got %+v", res)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("denied write_file must not create file")
	}

	// 2) Approve with allow_session=true.
	go func() {
		done <- reg.Execute(ctx, "conv-a", "m1", "call-ok", "write_file", writeArgs)
	}()
	deadline = time.Now().Add(2 * time.Second)
	for len(reg.Catalog().PendingApprovals) == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if err := reg.ResolveApproval("conv-a", "call-ok", true, true); err != nil {
		t.Fatalf("ResolveApproval allow failed: %v", err)
	}
	res = <-done
	if res.IsError || res.Status != "done" {
		t.Fatalf("approved write_file failed: %+v", res)
	}

	// 3) Second call in same conversation succeeds immediately without prompting.
	res2 := reg.Execute(ctx, "conv-a", "m2", "call-cached", "write_file", writeArgs)
	if res2.IsError || res2.Status != "done" {
		t.Fatalf("session-approved write_file failed: %+v", res2)
	}
}
