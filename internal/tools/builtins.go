package tools

import (
	"bufio"
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/openinfer/openinfer-studio/internal/auth"
	"github.com/openinfer/openinfer-studio/internal/diagnostics"
	"github.com/openinfer/openinfer-studio/internal/hardware"
	"github.com/openinfer/openinfer-studio/internal/processes"
)

const (
	maxToolOutputBytes = 64 << 10 // 64 KiB cap per tool result
	maxSearchFileBytes = 2 << 20  // 2 MiB per file when grepping
	maxFetchBodyBytes  = 1 << 20  // 1 MiB raw HTTP download cap
)

type builtinHandler func(ctx context.Context, cfg Config, args json.RawMessage) (string, error)

type builtinSpec struct {
	def Definition
	run builtinHandler
}

var builtinCatalog = []builtinSpec{
	// ---- Filesystem Read ----
	{
		def: Definition{
			Name:        "read_file",
			Source:      "builtin",
			Category:    CategoryFSRead,
			Description: "Read a UTF-8 text file from disk with optional 1-based start_line and end_line range.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "File path to read (absolute or starting with ~)"},
					"start_line": {"type": "integer", "description": "Optional 1-based start line (inclusive)"},
					"end_line": {"type": "integer", "description": "Optional 1-based end line (inclusive)"}
				},
				"required": ["path"]
			}`),
		},
		run: runReadFile,
	},
	{
		def: Definition{
			Name:        "list_directory",
			Source:      "builtin",
			Category:    CategoryFSRead,
			Description: "List files and folders inside a directory, optionally recursively up to max_depth.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "Directory path (defaults to home directory if omitted)"},
					"recursive": {"type": "boolean", "description": "Recurse into subdirectories"},
					"max_depth": {"type": "integer", "description": "Maximum recursion depth (default 2, max 6)"},
					"max_entries": {"type": "integer", "description": "Maximum entries to return (default 200, max 500)"}
				}
			}`),
		},
		run: runListDirectory,
	},
	{
		def: Definition{
			Name:        "find_files",
			Source:      "builtin",
			Category:    CategoryFSRead,
			Description: "Find files matching a glob pattern (e.g. '*.go') or case-insensitive name substring under a directory.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "Root directory to search"},
					"pattern": {"type": "string", "description": "Filename glob or substring to match"},
					"max_results": {"type": "integer", "description": "Maximum matching paths (default 100, max 300)"}
				},
				"required": ["path", "pattern"]
			}`),
		},
		run: runFindFiles,
	},
	{
		def: Definition{
			Name:        "search_text",
			Source:      "builtin",
			Category:    CategoryFSRead,
			Description: "Search for a literal string or regular expression across text files under a directory or single file.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "File or directory path to search"},
					"query": {"type": "string", "description": "Text or regex pattern to search for"},
					"regex": {"type": "boolean", "description": "Treat query as a regular expression"},
					"glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')"},
					"max_results": {"type": "integer", "description": "Maximum matches to return (default 50, max 200)"}
				},
				"required": ["path", "query"]
			}`),
		},
		run: runSearchText,
	},

	// ---- Filesystem Write ----
	{
		def: Definition{
			Name:        "write_file",
			Source:      "builtin",
			Category:    CategoryFSWrite,
			Dangerous:   true,
			Description: "Create, overwrite, or append to a text file on disk. Automatically creates missing parent directories.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "Destination file path"},
					"content": {"type": "string", "description": "Text content to write"},
					"append": {"type": "boolean", "description": "Append to existing file instead of overwriting"}
				},
				"required": ["path", "content"]
			}`),
		},
		run: runWriteFile,
	},
	{
		def: Definition{
			Name:        "edit_file",
			Source:      "builtin",
			Category:    CategoryFSWrite,
			Dangerous:   true,
			Description: "Replace an exact text block inside an existing file.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "File path to modify"},
					"old_text": {"type": "string", "description": "Exact substring to locate"},
					"new_text": {"type": "string", "description": "Replacement text"},
					"replace_all": {"type": "boolean", "description": "Replace every occurrence instead of requiring a unique match"}
				},
				"required": ["path", "old_text", "new_text"]
			}`),
		},
		run: runEditFile,
	},
	{
		def: Definition{
			Name:        "create_directory",
			Source:      "builtin",
			Category:    CategoryFSWrite,
			Dangerous:   true,
			Description: "Create a directory and any missing parent directories.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "Directory path to create"}
				},
				"required": ["path"]
			}`),
		},
		run: runCreateDirectory,
	},
	{
		def: Definition{
			Name:        "move_path",
			Source:      "builtin",
			Category:    CategoryFSWrite,
			Dangerous:   true,
			Description: "Move or rename a file or directory.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"source": {"type": "string", "description": "Existing path"},
					"destination": {"type": "string", "description": "New path"}
				},
				"required": ["source", "destination"]
			}`),
		},
		run: runMovePath,
	},
	{
		def: Definition{
			Name:        "delete_path",
			Source:      "builtin",
			Category:    CategoryFSWrite,
			Dangerous:   true,
			Description: "Delete a file or directory (set recursive:true to delete non-empty directories).",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "Path to remove"},
					"recursive": {"type": "boolean", "description": "Allow deleting non-empty directories"}
				},
				"required": ["path"]
			}`),
		},
		run: runDeletePath,
	},

	// ---- Command Execution (argv only; no shell strings) ----
	{
		def: Definition{
			Name:        "run_command",
			Source:      "builtin",
			Category:    CategoryRunCommand,
			Dangerous:   true,
			Description: "Execute a local program directly using an argument array (no shell). Returns exit code, stdout, and stderr.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"program": {"type": "string", "description": "Executable name (resolved in PATH) or absolute path, e.g. 'git', 'ls', 'python3'"},
					"args": {"type": "array", "items": {"type": "string"}, "description": "Argument array passed directly to the program"},
					"cwd": {"type": "string", "description": "Optional working directory"},
					"timeout_sec": {"type": "integer", "description": "Optional timeout in seconds (capped by settings)"}
				},
				"required": ["program"]
			}`),
		},
		run: runCommandTool,
	},

	// ---- System Info & Control ----
	{
		def: Definition{
			Name:        "get_system_info",
			Source:      "builtin",
			Category:    CategorySystemInfo,
			Description: "Get local OS, architecture, hostname, user, home directory, current time, CPU, memory, and GPU summary.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{}}`),
		},
		run: runGetSystemInfo,
	},
	{
		def: Definition{
			Name:        "list_processes",
			Source:      "builtin",
			Category:    CategorySystemInfo,
			Description: "List currently running OS processes, optionally filtered by a case-insensitive substring.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"filter": {"type": "string", "description": "Optional substring filter on process name or command"},
					"limit": {"type": "integer", "description": "Maximum rows to return (default 50, max 200)"}
				}
			}`),
		},
		run: runListProcesses,
	},
	{
		def: Definition{
			Name:        "read_env_var",
			Source:      "builtin",
			Category:    CategorySystemInfo,
			Description: "Read a non-sensitive environment variable by name. Credential/token/key variables are blocked.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"name": {"type": "string", "description": "Environment variable name (e.g. PATH, HOME, LANG)"}
				},
				"required": ["name"]
			}`),
		},
		run: runReadEnvVar,
	},
	{
		def: Definition{
			Name:        "open_path",
			Source:      "builtin",
			Category:    CategorySystemInfo,
			Dangerous:   true,
			Description: "Open a local file, folder, or http(s) URL with the system's default desktop application.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"target": {"type": "string", "description": "Local file/folder path or http(s) URL"}
				},
				"required": ["target"]
			}`),
		},
		run: runOpenPath,
	},

	// ---- Web Fetch ----
	{
		def: Definition{
			Name:        "fetch_url",
			Source:      "builtin",
			Category:    CategoryWebFetch,
			Dangerous:   true,
			Description: "Fetch a public http(s) web page or JSON endpoint and return readable text (blocks loopback and private IPs).",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"url": {"type": "string", "description": "Public http:// or https:// URL"},
					"max_chars": {"type": "integer", "description": "Maximum characters to return (default 16000, max 32000)"}
				},
				"required": ["url"]
			}`),
		},
		run: runFetchURL,
	},
}

func builtinGroupsList(cfg Config) []BuiltinGroup {
	return []BuiltinGroup{
		{
			ID:          CategoryFSRead,
			SettingKey:  SettingBuiltinFSRead,
			Label:       "Filesystem (Read)",
			Description: "View files, list folders, find filenames, and search text.",
			Dangerous:   false,
			Enabled:     cfg.Builtins[CategoryFSRead],
			Tools:       []string{"read_file", "list_directory", "find_files", "search_text"},
		},
		{
			ID:          CategoryFSWrite,
			SettingKey:  SettingBuiltinFSWrite,
			Label:       "Filesystem (Write)",
			Description: "Create, edit, move, and delete files or directories.",
			Dangerous:   true,
			Enabled:     cfg.Builtins[CategoryFSWrite],
			Tools:       []string{"write_file", "edit_file", "create_directory", "move_path", "delete_path"},
		},
		{
			ID:          CategoryRunCommand,
			SettingKey:  SettingBuiltinRunCommand,
			Label:       "Run Commands",
			Description: "Execute local programs directly (argv only, no shell) with timeout and process-tree cleanup.",
			Dangerous:   true,
			Enabled:     cfg.Builtins[CategoryRunCommand],
			Tools:       []string{"run_command"},
		},
		{
			ID:          CategorySystemInfo,
			SettingKey:  SettingBuiltinSystemInfo,
			Label:       "System Info & Control",
			Description: "Inspect hardware, OS, processes, safe env vars, and open files or URLs in desktop apps.",
			Dangerous:   false,
			Enabled:     cfg.Builtins[CategorySystemInfo],
			Tools:       []string{"get_system_info", "list_processes", "read_env_var", "open_path"},
		},
		{
			ID:          CategoryWebFetch,
			SettingKey:  SettingBuiltinWebFetch,
			Label:       "Web Fetch",
			Description: "Download and extract readable text from public http(s) URLs (loopback/private networks blocked).",
			Dangerous:   true,
			Enabled:     cfg.Builtins[CategoryWebFetch],
			Tools:       []string{"fetch_url"},
		},
	}
}

// ---- Path resolution & root sandboxing ----

func expandPath(p string) (string, error) {
	p = strings.TrimSpace(p)
	if p == "" {
		return "", errors.New("path is required")
	}
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("resolving home directory: %w", err)
		}
		if p == "~" {
			p = home
		} else {
			p = filepath.Join(home, p[2:])
		}
	}
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	return filepath.Clean(abs), nil
}

// evalExisting resolves symlinks for path or its deepest existing ancestor so
// symlink escapes outside allowedRoots are caught even for not-yet-created files.
func evalExisting(p string) string {
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		return filepath.Clean(resolved)
	}
	var tail []string
	cur := p
	for {
		parent := filepath.Dir(cur)
		if parent == cur {
			return filepath.Clean(p)
		}
		tail = append([]string{filepath.Base(cur)}, tail...)
		cur = parent
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			parts := append([]string{resolved}, tail...)
			return filepath.Clean(filepath.Join(parts...))
		}
	}
}

func isWithinRoot(target, root string) bool {
	rel, err := filepath.Rel(root, target)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func resolveAllowedPath(rawPath string, allowedRoots []string) (string, error) {
	abs, err := expandPath(rawPath)
	if err != nil {
		return "", err
	}
	if len(allowedRoots) == 0 {
		return abs, nil
	}
	evalTarget := evalExisting(abs)
	for _, r := range allowedRoots {
		rootAbs, err := expandPath(r)
		if err != nil {
			continue
		}
		evalRoot := evalExisting(rootAbs)
		if isWithinRoot(evalTarget, evalRoot) {
			return abs, nil
		}
	}
	return "", fmt.Errorf("path %q is outside configured allowed directories", abs)
}

func defaultDir(cfg Config) (string, error) {
	if len(cfg.AllowedRoots) > 0 {
		return expandPath(cfg.AllowedRoots[0])
	}
	return os.UserHomeDir()
}

// ---- Filesystem Read implementations ----

func runReadFile(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path      string `json:"path"`
		StartLine int    `json:"start_line"`
		EndLine   int    `json:"end_line"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(p)
	if err != nil {
		return "", err
	}
	if st.IsDir() {
		return "", fmt.Errorf("%q is a directory; use list_directory", p)
	}
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()

	// Check for binary data in initial chunk.
	head := make([]byte, 8192)
	n, _ := f.Read(head)
	if bytes.IndexByte(head[:n], 0) >= 0 {
		return "", fmt.Errorf("%q appears to be a binary file (%d bytes)", p, st.Size())
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return "", err
	}

	start := in.StartLine
	if start < 1 {
		start = 1
	}
	end := in.EndLine

	var b strings.Builder
	fmt.Fprintf(&b, "File: %s (%d bytes)\n", p, st.Size())
	br := bufio.NewReaderSize(f, 32<<10)
	lineNo := 0
	shown := 0
	truncated := false
	for {
		line, err := br.ReadString('\n')
		if len(line) > 0 {
			lineNo++
			if lineNo >= start && (end <= 0 || lineNo <= end) {
				entry := fmt.Sprintf("%d: %s", lineNo, strings.TrimRight(line, "\r\n"))
				if b.Len()+len(entry)+1 > maxToolOutputBytes-256 {
					truncated = true
					break
				}
				b.WriteString(entry)
				b.WriteByte('\n')
				shown++
			}
		}
		if err != nil {
			if !errors.Is(err, io.EOF) {
				return "", err
			}
			break
		}
		if end > 0 && lineNo >= end {
			break
		}
	}
	if truncated {
		fmt.Fprintf(&b, "... (truncated at line %d; pass start_line/end_line to read further)\n", lineNo)
	} else if shown == 0 {
		b.WriteString("(empty or line range out of bounds)\n")
	}
	return b.String(), nil
}

func runListDirectory(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path       string `json:"path"`
		Recursive  bool   `json:"recursive"`
		MaxDepth   int    `json:"max_depth"`
		MaxEntries int    `json:"max_entries"`
	}
	_ = json.Unmarshal(raw, &in)
	var p string
	var err error
	if strings.TrimSpace(in.Path) == "" {
		p, err = defaultDir(cfg)
	} else {
		p, err = resolveAllowedPath(in.Path, cfg.AllowedRoots)
	}
	if err != nil {
		return "", err
	}
	maxDepth := in.MaxDepth
	if maxDepth <= 0 {
		if in.Recursive {
			maxDepth = 2
		} else {
			maxDepth = 1
		}
	}
	if maxDepth > 6 {
		maxDepth = 6
	}
	maxEntries := in.MaxEntries
	if maxEntries <= 0 {
		maxEntries = 200
	}
	if maxEntries > 500 {
		maxEntries = 500
	}

	var b strings.Builder
	fmt.Fprintf(&b, "Directory: %s\n", p)
	count := 0
	truncated := false
	err = filepath.WalkDir(p, func(path string, d os.DirEntry, walkErr error) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if walkErr != nil {
			return nil
		}
		if path == p {
			return nil
		}
		rel, _ := filepath.Rel(p, path)
		depth := strings.Count(rel, string(filepath.Separator)) + 1
		if depth > maxDepth {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if count >= maxEntries {
			truncated = true
			return filepath.SkipAll
		}
		kind := "file"
		var size int64
		var mod string
		if info, ierr := d.Info(); ierr == nil {
			size = info.Size()
			mod = info.ModTime().UTC().Format("2006-01-02 15:04")
		}
		if d.IsDir() {
			kind = "dir"
		}
		fmt.Fprintf(&b, "%-4s %10d  %s  %s\n", kind, size, mod, rel)
		count++
		if d.IsDir() && (!in.Recursive || depth >= maxDepth) {
			return filepath.SkipDir
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	if count == 0 {
		b.WriteString("(empty directory)\n")
	}
	if truncated {
		fmt.Fprintf(&b, "... (truncated at %d entries)\n", maxEntries)
	}
	return b.String(), nil
}

var defaultSkipDirs = map[string]bool{
	".git": true, "node_modules": true, "__pycache__": true, ".venv": true, "venv": true,
}

func runFindFiles(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path       string `json:"path"`
		Pattern    string `json:"pattern"`
		MaxResults int    `json:"max_results"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if strings.TrimSpace(in.Pattern) == "" {
		return "", errors.New("pattern is required")
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	maxRes := clampInt(in.MaxResults, 1, 300)
	if in.MaxResults == 0 {
		maxRes = 100
	}
	patLower := strings.ToLower(in.Pattern)
	hasGlob := strings.ContainsAny(in.Pattern, "*?[")

	var matches []string
	err = filepath.WalkDir(p, func(path string, d os.DirEntry, walkErr error) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if walkErr != nil {
			return nil
		}
		if path != p && d.IsDir() && defaultSkipDirs[d.Name()] {
			return filepath.SkipDir
		}
		if path == p {
			return nil
		}
		name := d.Name()
		matched := false
		if hasGlob {
			matched, _ = filepath.Match(patLower, strings.ToLower(name))
		} else {
			matched = strings.Contains(strings.ToLower(name), patLower)
		}
		if matched {
			matches = append(matches, path)
			if len(matches) >= maxRes {
				return filepath.SkipAll
			}
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	if len(matches) == 0 {
		return fmt.Sprintf("No matches for %q under %s", in.Pattern, p), nil
	}
	return strings.Join(matches, "\n"), nil
}

func runSearchText(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path       string `json:"path"`
		Query      string `json:"query"`
		Regex      bool   `json:"regex"`
		Glob       string `json:"glob"`
		MaxResults int    `json:"max_results"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if in.Query == "" {
		return "", errors.New("query is required")
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	maxRes := clampInt(in.MaxResults, 1, 200)
	if in.MaxResults == 0 {
		maxRes = 50
	}
	var re *regexp.Regexp
	if in.Regex {
		re, err = regexp.Compile(in.Query)
		if err != nil {
			return "", fmt.Errorf("invalid regex: %w", err)
		}
	}
	queryLower := strings.ToLower(in.Query)

	var matches []string
	searchFile := func(fp string) error {
		st, err := os.Stat(fp)
		if err != nil || st.IsDir() || st.Size() > maxSearchFileBytes {
			return nil
		}
		data, err := os.ReadFile(fp)
		if err != nil || bytes.IndexByte(data, 0) >= 0 {
			return nil
		}
		sc := bufio.NewScanner(bytes.NewReader(data))
		sc.Buffer(make([]byte, 32<<10), 1<<20)
		lineNo := 0
		for sc.Scan() {
			lineNo++
			line := sc.Text()
			hit := false
			if re != nil {
				hit = re.MatchString(line)
			} else {
				hit = strings.Contains(strings.ToLower(line), queryLower)
			}
			if hit {
				snippet := strings.TrimSpace(line)
				if len(snippet) > 220 {
					snippet = snippet[:220] + "…"
				}
				matches = append(matches, fmt.Sprintf("%s:%d: %s", fp, lineNo, snippet))
				if len(matches) >= maxRes {
					return filepath.SkipAll
				}
			}
		}
		return nil
	}

	st, err := os.Stat(p)
	if err != nil {
		return "", err
	}
	if !st.IsDir() {
		_ = searchFile(p)
	} else {
		err = filepath.WalkDir(p, func(path string, d os.DirEntry, walkErr error) error {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if walkErr != nil {
				return nil
			}
			if d.IsDir() {
				if path != p && defaultSkipDirs[d.Name()] {
					return filepath.SkipDir
				}
				return nil
			}
			if in.Glob != "" {
				ok, _ := filepath.Match(strings.ToLower(in.Glob), strings.ToLower(d.Name()))
				if !ok {
					return nil
				}
			}
			return searchFile(path)
		})
		if err != nil {
			return "", err
		}
	}
	if len(matches) == 0 {
		return fmt.Sprintf("No matches for %q in %s", in.Query, p), nil
	}
	return strings.Join(matches, "\n"), nil
}

// ---- Filesystem Write implementations ----

func runWriteFile(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path    string `json:"path"`
		Content string `json:"content"`
		Append  bool   `json:"append"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return "", err
	}
	flag := os.O_CREATE | os.O_WRONLY
	if in.Append {
		flag |= os.O_APPEND
	} else {
		flag |= os.O_TRUNC
	}
	f, err := os.OpenFile(p, flag, 0o644)
	if err != nil {
		return "", err
	}
	n, werr := f.WriteString(in.Content)
	cerr := f.Close()
	if werr != nil {
		return "", werr
	}
	if cerr != nil {
		return "", cerr
	}
	action := "Wrote"
	if in.Append {
		action = "Appended"
	}
	return fmt.Sprintf("%s %d bytes to %s", action, n, p), nil
}

func runEditFile(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path       string `json:"path"`
		OldText    string `json:"old_text"`
		NewText    string `json:"new_text"`
		ReplaceAll bool   `json:"replace_all"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if in.OldText == "" {
		return "", errors.New("old_text must not be empty")
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	rawBytes, err := os.ReadFile(p)
	if err != nil {
		return "", err
	}
	orig := string(rawBytes)
	count := strings.Count(orig, in.OldText)
	if count == 0 {
		return "", errors.New("old_text not found in file")
	}
	if count > 1 && !in.ReplaceAll {
		return "", fmt.Errorf("old_text matched %d locations; provide more context or set replace_all:true", count)
	}
	var updated string
	if in.ReplaceAll {
		updated = strings.ReplaceAll(orig, in.OldText, in.NewText)
	} else {
		updated = strings.Replace(orig, in.OldText, in.NewText, 1)
	}
	if err := os.WriteFile(p, []byte(updated), 0o644); err != nil {
		return "", err
	}
	return fmt.Sprintf("Updated %s (%d replacement(s))", p, count), nil
}

func runCreateDirectory(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path string `json:"path"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(p, 0o755); err != nil {
		return "", err
	}
	return fmt.Sprintf("Created directory %s", p), nil
}

func runMovePath(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Source      string `json:"source"`
		Destination string `json:"destination"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	src, err := resolveAllowedPath(in.Source, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	dst, err := resolveAllowedPath(in.Destination, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return "", err
	}
	if err := os.Rename(src, dst); err != nil {
		return "", err
	}
	return fmt.Sprintf("Moved %s -> %s", src, dst), nil
}

func runDeletePath(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Path      string `json:"path"`
		Recursive bool   `json:"recursive"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	p, err := resolveAllowedPath(in.Path, cfg.AllowedRoots)
	if err != nil {
		return "", err
	}
	// Hard safety guard against catastrophic deletions.
	clean := filepath.Clean(p)
	if clean == string(filepath.Separator) || clean == filepath.VolumeName(clean)+string(filepath.Separator) {
		return "", errors.New("refusing to delete filesystem root")
	}
	if home, herr := os.UserHomeDir(); herr == nil && filepath.Clean(home) == clean {
		return "", errors.New("refusing to delete user home directory")
	}
	if in.Recursive {
		if err := os.RemoveAll(clean); err != nil {
			return "", err
		}
	} else {
		if err := os.Remove(clean); err != nil {
			return "", err
		}
	}
	return fmt.Sprintf("Deleted %s", clean), nil
}

// ---- Command Execution (argv only via internal/processes) ----

type limitedBuffer struct {
	limit     int
	buf       bytes.Buffer
	truncated bool
}

func (l *limitedBuffer) Write(p []byte) (int, error) {
	rem := l.limit - l.buf.Len()
	if rem <= 0 {
		l.truncated = true
		return len(p), nil
	}
	if len(p) > rem {
		l.buf.Write(p[:rem])
		l.truncated = true
		return len(p), nil
	}
	l.buf.Write(p)
	return len(p), nil
}

func runCommandTool(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Program    string   `json:"program"`
		Args       []string `json:"args"`
		Cwd        string   `json:"cwd"`
		TimeoutSec int      `json:"timeout_sec"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	prog := strings.TrimSpace(in.Program)
	if prog == "" {
		return "", errors.New("program is required")
	}
	if strings.ContainsAny(prog, "\x00\n\r") {
		return "", errors.New("invalid characters in program name")
	}
	var exe string
	var err error
	if filepath.IsAbs(prog) {
		exe = prog
	} else {
		exe, err = exec.LookPath(prog)
		if err != nil {
			return "", fmt.Errorf("program %q not found in PATH: %w", prog, err)
		}
	}
	var cwd string
	if strings.TrimSpace(in.Cwd) != "" {
		cwd, err = resolveAllowedPath(in.Cwd, cfg.AllowedRoots)
		if err != nil {
			return "", err
		}
	} else {
		cwd, _ = defaultDir(cfg)
	}

	timeoutSec := cfg.CommandTimeoutSec
	if timeoutSec <= 0 {
		timeoutSec = 30
	}
	if in.TimeoutSec > 0 && in.TimeoutSec < timeoutSec {
		timeoutSec = in.TimeoutSec
	}
	timeoutSec = clampInt(timeoutSec, 1, 300)

	stderrBuf := &limitedBuffer{limit: 16 << 10}
	stdoutBuf := &limitedBuffer{limit: 48 << 10}

	h, stdin, stdout, err := processes.StartPiped(processes.Spec{
		Exe:     exe,
		Args:    in.Args,
		Dir:     cwd,
		LogName: "tool-cmd",
	}, stderrBuf)
	if err != nil {
		return "", err
	}
	_ = stdin.Close()

	// Drain stdout concurrently while waiting.
	stdoutDone := make(chan struct{})
	go func() {
		defer close(stdoutDone)
		defer stdout.Close()
		_, _ = io.Copy(stdoutBuf, stdout)
	}()

	waitCh := make(chan struct {
		code int
		err  error
	}, 1)
	go func() {
		code, werr := h.Wait()
		waitCh <- struct {
			code int
			err  error
		}{code: code, err: werr}
	}()

	timer := time.NewTimer(time.Duration(timeoutSec) * time.Second)
	defer timer.Stop()

	var exitCode int
	timedOut := false
	canceled := false
	select {
	case res := <-waitCh:
		exitCode = res.code
	case <-timer.C:
		timedOut = true
		_ = h.KillTree()
		res := <-waitCh
		exitCode = res.code
	case <-ctx.Done():
		canceled = true
		_ = h.KillTree()
		res := <-waitCh
		exitCode = res.code
	}
	<-stdoutDone

	var b strings.Builder
	fmt.Fprintf(&b, "Command: %s %s\n", exe, strings.Join(in.Args, " "))
	fmt.Fprintf(&b, "Cwd: %s\n", cwd)
	fmt.Fprintf(&b, "Exit code: %d", exitCode)
	if timedOut {
		fmt.Fprintf(&b, " (timed out after %ds)", timeoutSec)
	} else if canceled {
		b.WriteString(" (canceled)")
	}
	b.WriteByte('\n')

	if outStr := diagnostics.Redact(stdoutBuf.buf.String()); outStr != "" {
		b.WriteString("\n--- stdout ---\n")
		b.WriteString(outStr)
		if stdoutBuf.truncated {
			b.WriteString("\n... (stdout truncated)")
		}
	}
	if errStr := diagnostics.Redact(stderrBuf.buf.String()); errStr != "" {
		b.WriteString("\n--- stderr ---\n")
		b.WriteString(errStr)
		if stderrBuf.truncated {
			b.WriteString("\n... (stderr truncated)")
		}
	}
	if canceled {
		return b.String(), ctx.Err()
	}
	return b.String(), nil
}

// ---- System Info & Control implementations ----

func runGetSystemInfo(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	host, _ := os.Hostname()
	home, _ := os.UserHomeDir()
	cwd, _ := os.Getwd()
	usrName := ""
	if u, err := user.Current(); err == nil {
		usrName = u.Username
	}
	hw := hardware.Detect(home, home)
	info := map[string]any{
		"os":            runtime.GOOS,
		"arch":          runtime.GOARCH,
		"os_version":    hw.OSVersion,
		"hostname":      host,
		"username":      usrName,
		"home_dir":      home,
		"cwd":           cwd,
		"local_time":    time.Now().Format(time.RFC3339),
		"utc_time":      time.Now().UTC().Format(time.RFC3339),
		"cpu_model":     hw.CPUModel,
		"logical_cores": hw.LogicalCores,
		"ram_total":     hw.RAMTotal,
		"ram_available": hw.RAMAvailable,
		"gpus":          hw.GPUs,
	}
	b, _ := json.MarshalIndent(info, "", "  ")
	return string(b), nil
}

func runListProcesses(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Filter string `json:"filter"`
		Limit  int    `json:"limit"`
	}
	_ = json.Unmarshal(raw, &in)
	limit := clampInt(in.Limit, 1, 200)
	if in.Limit == 0 {
		limit = 50
	}
	filter := strings.ToLower(strings.TrimSpace(in.Filter))

	type procRow struct {
		pid  int
		name string
		cmd  string
	}
	var rows []procRow

	switch runtime.GOOS {
	case "linux":
		entries, err := os.ReadDir("/proc")
		if err != nil {
			return "", err
		}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			pid, err := strconv.Atoi(e.Name())
			if err != nil {
				continue
			}
			commBytes, err := os.ReadFile(filepath.Join("/proc", e.Name(), "comm"))
			if err != nil {
				continue
			}
			name := strings.TrimSpace(string(commBytes))
			cmdlineBytes, _ := os.ReadFile(filepath.Join("/proc", e.Name(), "cmdline"))
			cmd := strings.TrimSpace(strings.ReplaceAll(string(cmdlineBytes), "\x00", " "))
			if cmd == "" {
				cmd = name
			}
			cmd = diagnostics.Redact(cmd)
			if filter != "" && !strings.Contains(strings.ToLower(name+" "+cmd), filter) {
				continue
			}
			rows = append(rows, procRow{pid: pid, name: name, cmd: cmd})
		}
		sort.Slice(rows, func(i, j int) bool { return rows[i].pid < rows[j].pid })
	case "windows":
		out, err := exec.CommandContext(ctx, "tasklist", "/FO", "CSV", "/NH").Output()
		if err != nil {
			return "", err
		}
		r := csv.NewReader(bytes.NewReader(out))
		for {
			rec, err := r.Read()
			if err != nil {
				break
			}
			if len(rec) < 2 {
				continue
			}
			pid, _ := strconv.Atoi(strings.TrimSpace(rec[1]))
			name := rec[0]
			if filter != "" && !strings.Contains(strings.ToLower(name), filter) {
				continue
			}
			rows = append(rows, procRow{pid: pid, name: name, cmd: name})
		}
	default:
		out, err := exec.CommandContext(ctx, "ps", "-eo", "pid=,comm=,args=").Output()
		if err != nil {
			return "", err
		}
		sc := bufio.NewScanner(bytes.NewReader(out))
		for sc.Scan() {
			fields := strings.Fields(sc.Text())
			if len(fields) < 2 {
				continue
			}
			pid, err := strconv.Atoi(fields[0])
			if err != nil {
				continue
			}
			name := fields[1]
			cmd := diagnostics.Redact(strings.Join(fields[2:], " "))
			if cmd == "" {
				cmd = name
			}
			if filter != "" && !strings.Contains(strings.ToLower(name+" "+cmd), filter) {
				continue
			}
			rows = append(rows, procRow{pid: pid, name: name, cmd: cmd})
		}
	}

	var b strings.Builder
	fmt.Fprintf(&b, "Processes (showing up to %d of %d matching):\n", limit, len(rows))
	for i, r := range rows {
		if i >= limit {
			break
		}
		cmd := r.cmd
		if len(cmd) > 140 {
			cmd = cmd[:140] + "…"
		}
		fmt.Fprintf(&b, "%7d  %-20s  %s\n", r.pid, r.name, cmd)
	}
	if len(rows) == 0 {
		b.WriteString("(no matching processes)\n")
	}
	return b.String(), nil
}

func runReadEnvVar(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Name string `json:"name"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	name := strings.TrimSpace(in.Name)
	if name == "" {
		return "", errors.New("name is required")
	}
	if auth.IsSensitiveKey(name) {
		return "", fmt.Errorf("reading sensitive environment variable %q is blocked", name)
	}
	v, ok := os.LookupEnv(name)
	if !ok {
		return fmt.Sprintf("%s is not set", name), nil
	}
	return fmt.Sprintf("%s=%s", name, diagnostics.Redact(v)), nil
}

func runOpenPath(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		Target string `json:"target"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	target := strings.TrimSpace(in.Target)
	if target == "" {
		return "", errors.New("target is required")
	}
	if strings.HasPrefix(target, "http://") || strings.HasPrefix(target, "https://") {
		u, err := url.Parse(target)
		if err != nil || u.Host == "" {
			return "", fmt.Errorf("invalid URL %q", target)
		}
	} else {
		p, err := resolveAllowedPath(target, cfg.AllowedRoots)
		if err != nil {
			return "", err
		}
		if _, err := os.Stat(p); err != nil {
			return "", err
		}
		target = p
	}

	var prog string
	var args []string
	switch runtime.GOOS {
	case "darwin":
		prog = "open"
		args = []string{target}
	case "windows":
		prog = "rundll32"
		args = []string{"url.dll,FileProtocolHandler", target}
	default:
		prog = "xdg-open"
		args = []string{target}
	}
	exe, err := exec.LookPath(prog)
	if err != nil {
		return "", fmt.Errorf("desktop opener %q not found: %w", prog, err)
	}
	cmd := exec.CommandContext(ctx, exe, args...)
	if err := cmd.Start(); err != nil {
		return "", fmt.Errorf("opening %q: %w", target, err)
	}
	go func() { _ = cmd.Wait() }()
	return fmt.Sprintf("Opened %s", target), nil
}

// ---- Web Fetch (with loopback/private IP SSRF guard) ----

var (
	reScript = regexp.MustCompile(`(?is)<script[^>]*>.*?</script>`)
	reStyle  = regexp.MustCompile(`(?is)<style[^>]*>.*?</style>`)
	reTags   = regexp.MustCompile(`(?s)<[^>]+>`)
	reSpaces = regexp.MustCompile(`[ \t]+`)
	reLines  = regexp.MustCompile(`\n{3,}`)
)

func isBlockedIP(ip net.IP) bool {
	if ip == nil {
		return true
	}
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast() || ip.IsUnspecified() || ip.IsMulticast()
}

func runFetchURL(ctx context.Context, cfg Config, raw json.RawMessage) (string, error) {
	var in struct {
		URL      string `json:"url"`
		MaxChars int    `json:"max_chars"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	u, err := url.Parse(strings.TrimSpace(in.URL))
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", errors.New("url must be a valid http:// or https:// URL")
	}
	host := strings.ToLower(u.Hostname())
	if host == "localhost" || strings.HasSuffix(host, ".localhost") || strings.HasSuffix(host, ".local") {
		return "", errors.New("fetching loopback or local hostnames is blocked")
	}
	if ip := net.ParseIP(host); ip != nil && isBlockedIP(ip) {
		return "", errors.New("fetching loopback or private IP addresses is blocked")
	}

	maxChars := clampInt(in.MaxChars, 500, 32000)
	if in.MaxChars == 0 {
		maxChars = 16000
	}

	dialer := &net.Dialer{Timeout: 10 * time.Second}
	tr := &http.Transport{
		DialContext: func(dctx context.Context, network, addr string) (net.Conn, error) {
			h, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, err
			}
			ips, err := net.DefaultResolver.LookupIPAddr(dctx, h)
			if err != nil {
				return nil, err
			}
			for _, ip := range ips {
				if isBlockedIP(ip.IP) {
					return nil, fmt.Errorf("blocked connection to private/loopback IP %s", ip.IP)
				}
			}
			if len(ips) == 0 {
				return nil, errors.New("host resolved to no IP addresses")
			}
			return dialer.DialContext(dctx, network, net.JoinHostPort(ips[0].IP.String(), port))
		},
	}
	client := &http.Client{
		Transport: tr,
		Timeout:   20 * time.Second,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("too many redirects")
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return errors.New("disallowed redirect scheme")
			}
			return nil
		},
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "OpenInfer-Studio/1.0")
	req.Header.Set("Accept", "text/html, text/plain, application/json, */*;q=0.5")

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxFetchBodyBytes))
	if err != nil {
		return "", err
	}
	text := string(body)
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "html") {
		text = stripHTML(text)
	}
	text = strings.TrimSpace(text)
	truncated := false
	if len(text) > maxChars {
		text = text[:maxChars]
		truncated = true
	}
	var b strings.Builder
	fmt.Fprintf(&b, "URL: %s\nHTTP %d (%s)\n\n%s", resp.Request.URL.String(), resp.StatusCode, resp.Header.Get("Content-Type"), text)
	if truncated {
		b.WriteString("\n... (truncated)")
	}
	return b.String(), nil
}

func stripHTML(s string) string {
	s = reScript.ReplaceAllString(s, " ")
	s = reStyle.ReplaceAllString(s, " ")
	s = strings.ReplaceAll(s, "</p>", "\n")
	s = strings.ReplaceAll(s, "<br>", "\n")
	s = strings.ReplaceAll(s, "<br/>", "\n")
	s = strings.ReplaceAll(s, "</div>", "\n")
	s = strings.ReplaceAll(s, "</li>", "\n")
	s = reTags.ReplaceAllString(s, " ")
	s = strings.ReplaceAll(s, "&nbsp;", " ")
	s = strings.ReplaceAll(s, "&amp;", "&")
	s = strings.ReplaceAll(s, "&lt;", "<")
	s = strings.ReplaceAll(s, "&gt;", ">")
	s = strings.ReplaceAll(s, "&quot;", `"`)
	s = strings.ReplaceAll(s, "&#39;", "'")
	s = reSpaces.ReplaceAllString(s, " ")
	s = reLines.ReplaceAllString(s, "\n\n")
	return s
}
