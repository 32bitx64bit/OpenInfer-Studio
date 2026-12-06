// Package models manages the local model library: scanning, GGUF metadata,
// split/projector grouping, aliases, favorites, notes, presets, and files.
package models

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/openinfer/openinfer-studio/internal/gguf"
	"github.com/openinfer/openinfer-studio/internal/sdmodel"
)

var now = func() string { return time.Now().UTC().Format(time.RFC3339Nano) }

// ErrEmptyDisplayName is returned when a PATCH tries to clear the library name.
var ErrEmptyDisplayName = errors.New("display name cannot be empty")

// Filename quant / split patterns used when deriving a display alias.
var (
	aliasQuantRe = regexp.MustCompile(`(?i)[.\-_]((?:(?:UD|OID)-)?(?:IQ[1-4](?:_[A-Z0-9]+)+|Q[1-8]_[A-Z0-9_]+(?:_[SMXL])?|F16|F32|BF16|TQ[12]_0|MXFP4|Q4_0))`)
	aliasSplitRe = regexp.MustCompile(`(?i)-(\d{5})-of-(\d{5})$`)
	// Trailing quant on a display name, including a space separator
	// ("Muse Glimmer 30B Assistant Q4_K_M").
	trailingQuantRe = regexp.MustCompile(`(?i)[.\-_\s]+(?:(?:UD|OID)-)?(?:IQ[1-4](?:_[A-Z0-9]+)+|Q[1-8]_[A-Z0-9_]+(?:_[SMXL])?|F16|F32|BF16|TQ[12]_0|MXFP4|Q4_0)$`)
)

// goodAlias reports whether a GGUF general.name (or existing DB alias) is
// usable as a display name. Upstream converters sometimes leave stubs like
// "Hf" in general.name.
func goodAlias(s string) bool {
	s = strings.TrimSpace(s)
	if len(s) < 4 {
		return false
	}
	if strings.Contains(s, "/") {
		// Hugging Face repo ids (author/name) are not display names.
		return false
	}
	switch strings.ToLower(s) {
	case "model", "gguf", "untitled", "unknown", "none":
		return false
	}
	return true
}

// DisplayNameFromRepo turns a Hugging Face id into a library title
// ("Blackfrost-AI/Muse-Glimmer-30B-Abliterated-BF16" → "Muse-Glimmer-30B-Abliterated").
func DisplayNameFromRepo(repo string) string {
	repo = strings.TrimSpace(repo)
	if i := strings.LastIndex(repo, "/"); i >= 0 {
		repo = repo[i+1:]
	}
	return StripTrailingQuant(repo)
}

// StripTrailingQuant removes a filename/display-name quant suffix so a new
// level can be appended (F16 → Q4_K_M, Q8_0 → Q4_K_M, …).
func StripTrailingQuant(s string) string {
	s = strings.TrimSpace(s)
	for {
		next := strings.TrimSpace(trailingQuantRe.ReplaceAllString(s, ""))
		if next == s {
			return next
		}
		s = next
	}
}

// QuantizedAlias is the library display name for a newly quantized GGUF:
// the source model's name with the new quant level at the end.
func QuantizedAlias(name, ftype string) string {
	name = strings.TrimSpace(name)
	ftype = strings.TrimSpace(ftype)
	base := StripTrailingQuant(name)
	if base == "" {
		base = name
	}
	if ftype == "" {
		return base
	}
	return strings.TrimSpace(base + " " + ftype)
}

func isLocalLayout(path string) bool {
	for p := filepath.Clean(path); p != "." && p != string(os.PathSeparator); {
		if strings.HasPrefix(filepath.Base(p), "local--") {
			return true
		}
		next := filepath.Dir(p)
		if next == p {
			break
		}
		p = next
	}
	return false
}

// deriveAlias chooses a human-readable library alias. Prefer a solid
// general.name; otherwise build one from the GGUF filename or the managed
// Hugging Face repo folder (author--Repo-Name-GGUF/…). Local quantize/import
// outputs append the quant level so they are distinct from the source.
func deriveAlias(primaryPath, ggufName, quantization string) string {
	alias := deriveAliasBase(primaryPath, ggufName)
	if quantization != "" && isLocalLayout(primaryPath) {
		return QuantizedAlias(alias, quantization)
	}
	return alias
}

func deriveAliasBase(primaryPath, ggufName string) string {
	ggufName = strings.TrimSpace(ggufName)
	if i := strings.LastIndex(ggufName, "/"); i >= 0 && i+1 < len(ggufName) {
		ggufName = ggufName[i+1:]
	}
	if goodAlias(ggufName) {
		return strings.TrimSpace(ggufName)
	}
	base := strings.TrimSuffix(filepath.Base(primaryPath), ".gguf")
	base = aliasSplitRe.ReplaceAllString(base, "")
	cleaned := aliasQuantRe.ReplaceAllString(base, "")
	cleaned = regexp.MustCompile(`[-_.]{2,}`).ReplaceAllString(cleaned, "-")
	cleaned = strings.Trim(cleaned, "._- ")
	if goodAlias(cleaned) {
		return cleaned
	}
	if goodAlias(base) {
		return base
	}
	// Managed download layout: …/author--Repo-Name-GGUF/<group>/<file>.gguf
	repoDir := filepath.Base(filepath.Dir(filepath.Dir(primaryPath)))
	if _, name, ok := strings.Cut(repoDir, "--"); ok {
		repoDir = name
	}
	repoDir = regexp.MustCompile(`(?i)-gguf$`).ReplaceAllString(repoDir, "")
	repoDir = strings.ReplaceAll(repoDir, "-", " ")
	repoDir = strings.Join(strings.Fields(repoDir), " ")
	if goodAlias(repoDir) {
		return repoDir
	}
	if cleaned != "" {
		return cleaned
	}
	if base != "" {
		return base
	}
	if strings.TrimSpace(ggufName) != "" {
		return strings.TrimSpace(ggufName)
	}
	return filepath.Base(primaryPath)
}

// Model is the library view of one logical model (possibly split).
type Model struct {
	ID            string          `json:"id"`
	Alias         string          `json:"alias"`
	Favorite      bool            `json:"favorite"`
	Notes         string          `json:"notes"`
	PrimaryPath   string          `json:"primary_path"`
	ProjectorPath string          `json:"projector_path"`
	SizeBytes     int64           `json:"size_bytes"`
	Quantization  string          `json:"quantization"`
	Architecture  string          `json:"architecture"`
	Parameters    int64           `json:"parameters"`
	ContextLength int             `json:"context_length"`
	Metadata      json.RawMessage `json:"metadata"`
	SourceRepo    string          `json:"source_repo"`
	PinnedRuntime string          `json:"pinned_runtime"`
	PinnedBackend string          `json:"pinned_backend"`
	LastLoadedAt  string          `json:"last_loaded_at"`
	LastRuntime   string          `json:"last_runtime"`
	LastResult    string          `json:"last_result"`
	Files         []string        `json:"files"` // all shards + projector
	Modality      string          `json:"modality"`
	UISummary     *UISummary      `json:"ui_summary,omitempty"`
	CreatedAt     string          `json:"created_at"`
}

type EventSink interface {
	Publish(event string, payload any)
}

type Library struct {
	db       *sql.DB
	managed  string // managed models dir
	log      *slog.Logger
	events   EventSink
	maxDepth int
}

func NewLibrary(db *sql.DB, managedDir string, events EventSink, log *slog.Logger) *Library {
	return &Library{db: db, managed: managedDir, events: events, log: log, maxDepth: 6}
}

// Directories returns registered model directories (managed first).
func (l *Library) Directories() ([]map[string]any, error) {
	out := []map[string]any{{"id": "managed", "path": l.managed, "managed": true}}
	rows, err := l.db.Query(`SELECT id, path FROM model_directories ORDER BY created_at`)
	if err != nil {
		return out, nil
	}
	defer rows.Close()
	for rows.Next() {
		var id, p string
		if rows.Scan(&id, &p) == nil {
			out = append(out, map[string]any{"id": id, "path": p, "managed": false})
		}
	}
	return out, nil
}

// AddDirectory registers an extra model directory.
func (l *Library) AddDirectory(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(abs)
	if err != nil || !st.IsDir() {
		return "", fmt.Errorf("not a directory: %s", abs)
	}
	id := uuid.NewString()
	_, err = l.db.Exec(`INSERT INTO model_directories(id,path,managed,created_at) VALUES (?,?,0,?)`, id, abs, now())
	return id, err
}

// RemoveDirectory unregisters a directory (files are never deleted).
func (l *Library) RemoveDirectory(id string) error {
	_, err := l.db.Exec(`DELETE FROM model_directories WHERE id = ?`, id)
	return err
}

var splitSuffix = regexp.MustCompile(`(?i)-\d{5}-of-\d{5}\.gguf$`)

// diffusionWeightExts are non-GGUF weights an sd.cpp checkpoint row can use.
var diffusionWeightExts = []string{".safetensors", ".ckpt", ".pt", ".pth", ".bin"}

// IsDiffusionWeightPath reports whether a path is an sd.cpp-loadable
// non-GGUF weight file.
func IsDiffusionWeightPath(path string) bool {
	lower := strings.ToLower(path)
	for _, ext := range diffusionWeightExts {
		if strings.HasSuffix(lower, ext) {
			return true
		}
	}
	return false
}

// ClassifyModality returns the library modality for a scanned primary file:
// "llm" (GGUF, existing behavior) or "diffusion" (sd.cpp checkpoint).
func ClassifyModality(primaryPath string) string {
	if IsDiffusionWeightPath(primaryPath) {
		return "diffusion"
	}
	return "llm"
}

// modalityFor returns the library modality for a scanned GGUF row: SD
// image/video checkpoints are "diffusion", everything else stays "llm".
func modalityFor(isSDGGUF bool) string {
	if isSDGGUF {
		return "diffusion"
	}
	return "llm"
}

// canvasLengthFor keeps the block-diffusion-LM canvas length only for
// actual block-diffusion LMs (DiffusionGemma). SD checkpoints report 0.
func canvasLengthFor(md *gguf.Metadata, isSDGGUF bool) uint32 {
	if isSDGGUF {
		return 0
	}
	return md.CanvasLength
}

// diffusionFileHints are file-name fragments that can never be a pipeline
// component or an LLM shard.
var diffusionFileHints = []string{
	"unet", "diffusion_model", "model.diffusion", "checkpoint",
	"-ckpt", "_ckpt", ".ckpt", "pruned", "emaonly", "ema-only",
	"sd15", "sd-15", "sd1.", "v1-5", "v1.5", "sdxl", "sd-xl", "sd3",
	"flux", "qwen-image", "qwen_image", "wan2", "wan-2",
	"hunyuan", "ltx", "minimax", "playground", "illustrious",
}

// diffusionRepoHints are fragments of a managed <owner>--<repo> folder that
// say the repository is a generator. A repo name speaks for every file in
// it, so a file named just "model.safetensors" still counts.
var diffusionRepoHints = []string{
	"comfy-org--", "stable-diffusion", "sdxl", "sd3", "flux", "qwen-image", "qwen_image",
	"wan2", "wan-2", "hunyuan", "ltx", "minimax", "mochi", "cogvideo", "playground", "illustrious",
}

// isUnambiguousDiffusionName is the name fallback for weight files whose
// header cannot be read or whose tensors no signature recognizes. Only names
// that can never be a pipeline component or an LLM shard qualify (component
// filenames are rejected by sdmodel.ComponentRole before this runs); the
// managed repository folder counts too.
func isUnambiguousDiffusionName(path string) bool {
	base := strings.ToLower(filepath.Base(path))
	for _, hint := range diffusionFileHints {
		if strings.Contains(base, hint) {
			return true
		}
	}
	for _, seg := range strings.Split(strings.ToLower(filepath.ToSlash(path)), "/") {
		if !strings.Contains(seg, "--") {
			continue
		}
		for _, hint := range diffusionRepoHints {
			if strings.Contains(seg, hint) {
				return true
			}
		}
	}
	return false
}

// isStandaloneDiffusionWeight reports whether a non-GGUF weight file is a
// standalone image/video generator (a library-worthy checkpoint) rather
// than a pipeline component or an unrelated LLM shard. Component roles,
// LoRAs and files with no diffusion-tensor evidence are rejected: a VAE,
// text encoder, CLIP/T5 tower, upscaler or ControlNet must never appear as
// a loadable image model, and HF LLM safetensors shards must not either.
func isStandaloneDiffusionWeight(path string) bool {
	ok, _ := diffusionWeightVerdict(path)
	return ok
}

// diffusionWeightVerdict is isStandaloneDiffusionWeight with the reason, so a
// weight the library leaves out can say why. In order: what the download
// recorded, a component by name, diffusion tensors, a component by tensors,
// and last a name hint for tensors no signature knows (never for an LLM).
func diffusionWeightVerdict(path string) (bool, string) {
	if role, ok := sdmodel.DeclaredRole(path); ok {
		if role == sdmodel.RoleModel {
			return true, "recorded by the download as the diffusion model"
		}
		return false, "recorded by the download as " + role
	}
	if role := sdmodel.ComponentRole(path, nil); role != "" {
		return false, "pipeline component by name (" + role + ")"
	}
	tensors, err := sdmodel.TensorNames(path)
	if err != nil || len(tensors) == 0 {
		if isUnambiguousDiffusionName(path) {
			return true, "name says generator (header unreadable)"
		}
		return false, "header unreadable and no generator name hint"
	}
	if sdmodel.DiffusionKind(tensors) != "" {
		return true, "diffusion tensors"
	}
	if role := sdmodel.ComponentRole(path, tensors); role != "" {
		return false, "pipeline component by tensors (" + role + ")"
	}
	if sdmodel.LooksLikeLLM(tensors) {
		return false, "language-model tensors"
	}
	if isUnambiguousDiffusionName(path) {
		return true, "name says generator (tensors not recognized)"
	}
	return false, "no diffusion evidence in tensors or name"
}

// isDiffusionRepoComponent reports whether a GGUF is a pipeline component
// of a managed diffusion repo (a text-encoder/VAE/CLIP GGUF sitting under
// components/, vae/ or text_encoders/ of a repo that also holds a diffusion
// checkpoint) rather than a standalone chat LLM. Plain LLM GGUFs in
// ordinary model directories are never affected.
func isDiffusionRepoComponent(path string) bool {
	if role, ok := sdmodel.DeclaredRole(path); ok {
		return role != sdmodel.RoleModel
	}
	lower := strings.ToLower(filepath.ToSlash(path))
	for _, seg := range []string{"/components/", "/vae/", "/text_encoders/", "/text_encoder/",
		"/clip_l/", "/clip_g/", "/clip_vision/", "/taesd/", "/controlnet/", "/control_net/", "/lora/"} {
		if strings.Contains(lower, seg) {
			return true
		}
	}
	base := strings.ToLower(filepath.Base(path))
	switch sdmodel.ComponentRole(base, nil) {
	case "", sdmodel.RoleLoRA:
		return false
	case sdmodel.RoleLLM:
		// An LLM-named GGUF (Qwen2.5 / Qwen3-VL, Mistral, …) is a chat model
		// in its own right; it is a text encoder only when the name or repo
		// folder says the download is a generator.
		return isUnambiguousDiffusionName(path)
	}
	return true
}

// isPipelineComponentFile reports whether an on-disk weight currently
// classifies as a diffusion pipeline component (VAE, text encoder, CLIP,
// LoRA, ControlNet, upscaler) or a non-standalone shard. Such files must
// never hold their own library row.
func isPipelineComponentFile(path string) bool {
	if strings.HasSuffix(strings.ToLower(path), ".gguf") {
		return isDiffusionRepoComponent(path)
	}
	if !IsDiffusionWeightPath(path) {
		return false
	}
	return !isStandaloneDiffusionWeight(path)
}

// Scan walks all registered directories, parses GGUF headers, groups split
// sets and pairs projectors, and upserts the library.
func (l *Library) Scan() (int, error) {
	dirs, err := l.Directories()
	if err != nil {
		return 0, err
	}
	type found struct {
		path string
		size int64
	}
	var ggufs []found
	var checkpoints []found
	for _, d := range dirs {
		root := d["path"].(string)
		baseDepth := strings.Count(filepath.Clean(root), string(os.PathSeparator))
		_ = filepath.WalkDir(root, func(p string, e os.DirEntry, err error) error {
			if err != nil {
				return nil // unreadable entries are skipped, never fatal
			}
			depth := strings.Count(filepath.Clean(p), string(os.PathSeparator)) - baseDepth
			if e.IsDir() {
				if depth > l.maxDepth {
					return filepath.SkipDir
				}
				// Skip hidden dirs and our own partial trees.
				if strings.HasPrefix(e.Name(), ".") && depth > 0 {
					return filepath.SkipDir
				}
				return nil
			}
			lower := strings.ToLower(e.Name())
			if strings.HasSuffix(lower, ".gguf") {
				// Pipeline-component GGUFs (a text-encoder GGUF under
				// components/ of a diffusion repo) are not chat LLMs and
				// must not become library rows.
				if isDiffusionRepoComponent(p) {
					return nil
				}
				if st, err := e.Info(); err == nil {
					ggufs = append(ggufs, found{p, st.Size()})
				}
				return nil
			}
			// Diffusion checkpoints (sd.cpp): safetensors / ckpt / pt bundles.
			// Only standalone generators become library rows — pipeline
			// components (VAE, text encoders, CLIP/T5, LoRA, ControlNet,
			// upscalers) and HF LLM safetensors shards are skipped.
			if IsDiffusionWeightPath(e.Name()) {
				if st, err := e.Info(); err == nil {
					if ok, why := diffusionWeightVerdict(p); ok {
						checkpoints = append(checkpoints, found{p, st.Size()})
					} else {
						// The file a user downloaded and cannot find: say
						// why it is not a library model.
						l.log.Info("weight file left out of the library", "path", p, "why", why)
					}
				}
			}
			return nil
		})
	}

	// Group by model stem (split sets share a stem).
	groups := map[string][]found{}
	projectors := map[string]found{} // by directory
	for _, g := range ggufs {
		lower := strings.ToLower(filepath.Base(g.path))
		if strings.Contains(lower, "mmproj") || strings.Contains(lower, "mm-proj") {
			projectors[filepath.Dir(g.path)] = g
			continue
		}
		stem := g.path
		if splitSuffix.MatchString(stem) {
			stem = splitSuffix.ReplaceAllString(stem, "")
		} else {
			stem = strings.TrimSuffix(stem, ".gguf")
		}
		groups[stem] = append(groups[stem], g)
	}

	count := 0
	for _, files := range groups {
		sort.Slice(files, func(i, j int) bool { return files[i].path < files[j].path })
		primary := files[0].path
		// Full validation: header metadata + tensor-table integrity. Files
		// with tensor errors are kept in the library but flagged, so the user
		// sees the problem before attempting a load.
		tensorIssues, md, err := gguf.ValidateFile(primary)
		if err != nil {
			l.log.Warn("skipping unreadable gguf", "path", primary, "err", err)
			continue
		}
		if len(tensorIssues) > 0 {
			l.log.Warn("gguf tensor validation failed", "path", primary, "issues", tensorIssues)
		}
		// Path/name heuristics catch draft sidecars (mtp-, eagle3-, …) and
		// community draft names that still use a normal architecture string.
		md.ApplySpeculativeFlags(primary)
		md.ApplyEmbeddingFlags(primary)
		// Inspect shard tensor tables once for both Engram/PLE and built-in MTP
		// heads (which may live in non-primary shards of split GGUFs like Qwen 4).
		shardPaths := make([]string, len(files))
		for i, f := range files {
			shardPaths[i] = f.path
		}
		if !md.SpeculativeDraft && !md.IsEmbedding {
			if hasMTP, nLayers := gguf.DetectMTPFiles(shardPaths, md); hasMTP {
				md.HasMTP = true
				if nLayers > md.NextnPredictLayers {
					md.NextnPredictLayers = nLayers
				}
			}
		}
		// Tensor-name evidence for KV-less SD-GGUF conversions
		// (e.g. Qwen-Image): diffusion transformer signatures cannot be
		// seen in KV, so read the tensor table before flagging.
		tensorNames := diffusionTensorNames(primary)
		md.ApplyDiffusionFlagsTensors(primary, tensorNames)
		// Overlay filename quants (Q6_K, …) even on KV-less SD-GGUFs:
		// general.file_type is absent so Quantization would stay empty,
		// leaving Library rows without a quant tag.
		if q := gguf.OverlayDynamicQuant(primary, md.Name, md.Quantization); q != "" {
			md.Quantization = q
		}
		if md.Quantization == "" {
			if q := diffusionQuantFromName(primary); q != "" {
				md.Quantization = q
			}
		}
		// SD-GGUF family without tensor evidence yet: keep the name-based
		// signal inside metadata so the UI can still tag image/video.
		sdKind := diffusionFamilyKind(primary, md.Name)
		if sdKind == "" && len(tensorNames) > 0 {
			sdKind = gguf.SDKindFromTensors(tensorNames)
		}
		var total int64
		for _, f := range files {
			total += f.size
		}
		var proj string
		var projHasVision, projHasAudio bool
		// Never pair an mmproj with a speculative draft or embedding model —
		// neither is a multimodal chat target.
		if !md.SpeculativeDraft && !md.IsEmbedding {
			if p, ok := projectors[filepath.Dir(primary)]; ok {
				proj = p.path
				total += p.size
				if _, pmd, perr := gguf.ValidateFile(proj); perr == nil {
					// Trust parsed encoder flags. Do not let filename heuristics
					// override a vision-only mmproj that sets has_audio=false.
					projHasVision = pmd.HasVision
					projHasAudio = pmd.HasAudio
					if pmd.Projector && !projHasVision && !projHasAudio {
						projHasVision = true
					}
				} else {
					// Parse failed — fall back to conservative filename hints.
					plower := strings.ToLower(filepath.Base(proj) + " " + filepath.Base(primary))
					for _, h := range []string{
						"ultravox", "voxtral", "whisper", "qwen2-audio", "qwen3-asr",
						"-asr-", "_asr_", "seallm-audio", "-audio-", "_audio_",
						"-omni-", "_omni_", "omni-",
					} {
						if strings.Contains(plower, h) {
							projHasAudio = true
						}
					}
					for _, h := range []string{"llava", "vision", "vl-", "pixtral", "internvl", "smolvlm"} {
						if strings.Contains(plower, h) {
							projHasVision = true
						}
					}
					if !projHasVision && !projHasAudio {
						projHasVision = true // paired mmproj ⇒ assume vision
					}
				}
			}
		}
		hasVision := md.HasVision || projHasVision
		hasAudio := md.HasAudio || projHasAudio
		multimodal := md.Multimodal || hasVision || hasAudio || proj != ""
		if md.SpeculativeDraft || md.IsEmbedding {
			hasVision, hasAudio, multimodal = false, false, false
			proj = ""
		}
		if md.IsDiffusion {
			hasVision, hasAudio, multimodal = false, false, false
			proj = ""
		}
		// SD-GGUF image/video checkpoints are library diffusion targets,
		// not chat LLMs: modality "diffusion" and the block-diffusion-LM
		// flags cleared. is_diffusion + canvas_length stay reserved for
		// block-diffusion LMs (DiffusionGemma), which load via the LLM path.
		isSDGGUF := gguf.IsSDCheckpoint(primary, primary, tensorNames)
		// A download that recorded this GGUF as the diffusion model settles it
		// for architectures no tensor signature knows.
		if role, ok := sdmodel.DeclaredRole(primary); ok && role == sdmodel.RoleModel {
			isSDGGUF = true
			if sdKind == "" {
				sdKind = sdmodel.DeclaredKind(primary)
				if sdKind == "" {
					sdKind = diffusionKindHint(primary)
				}
			}
		}
		meta := map[string]any{
			"name": md.Name, "tokenizer": md.Tokenizer,
			"multimodal": multimodal, "has_vision": hasVision, "has_audio": hasAudio,
			"speculative_draft":    md.SpeculativeDraft,
			"has_mtp":              md.HasMTP,
			"nextn_predict_layers": md.NextnPredictLayers,
			"spec_type":            md.SpecType,
			"is_embedding":         md.IsEmbedding,
			"is_reranker":          md.IsReranker,
			"pooling_type":         md.PoolingType,
			"embedding_length_out": md.EmbeddingLengthOut,
			"is_diffusion":         md.IsDiffusion && !isSDGGUF,
			"canvas_length":        canvasLengthFor(md, isSDGGUF),
			"modality":             modalityFor(isSDGGUF),
			"diffusion_kind":       sdKind,
			"sd_family":            diffusionFamilyName(primary, md.Name),
			"sd_tensors":           len(tensorNames) > 0 && sdKind != "" && gguf.SDKindFromTensors(tensorNames) != "",
			"version":              md.Version,
			"block_count":          md.BlockCount, "head_count": md.HeadCount,
			"head_count_kv": md.HeadCountKV, "head_count_kv_layers": md.HeadCountKVLayers,
			"head_dim": md.HeadDim, "value_dim": md.ValueDim,
			"head_dim_swa": md.HeadDimSWA, "value_dim_swa": md.ValueDimSWA,
			"sliding_window": md.SlidingWindow, "sliding_window_pattern": md.SlidingWindowPattern,
			"shared_kv_layers": md.SharedKVLayers, "full_attention_interval": md.FullAttentionInterval,
			"ssm_state_size": md.SSMStateSize, "ssm_inner_size": md.SSMInnerSize,
			"embedding_length": md.Embedding,
			"tensor_errors":    tensorIssues,
		}
		if md.Reasoning.Controllable() || md.Reasoning.CanPreserve {
			meta["reasoning"] = md.Reasoning
		}
		if md.Loop != nil && md.Loop.IsLooped {
			meta["loop"] = md.Loop
		}
		if engram := gguf.DetectEngramFiles(shardPaths, md); engram != nil && engram.HasEngram {
			meta["engram"] = engram
		}
		metaJSON, _ := json.Marshal(meta)
		id := stableID(primary)
		alias := deriveAlias(primary, md.Name, md.Quantization)
		_, err = l.db.Exec(`INSERT INTO models
			(id,alias,primary_path,projector_path,size_bytes,quantization,architecture,parameters,
			 context_length,metadata_json,created_at,updated_at)
			VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
			ON CONFLICT(id) DO UPDATE SET
			 primary_path=excluded.primary_path, projector_path=excluded.projector_path,
			 size_bytes=excluded.size_bytes, quantization=excluded.quantization,
			 architecture=excluded.architecture, parameters=excluded.parameters,
			 context_length=excluded.context_length, metadata_json=excluded.metadata_json,
			 updated_at=excluded.updated_at,
			 alias=CASE
			   WHEN length(trim(models.alias)) < 4
			     OR lower(trim(models.alias)) IN ('model','gguf','untitled','unknown','none')
			   THEN excluded.alias
			   WHEN instr(models.alias, '/') > 0
			   THEN excluded.alias
			   WHEN trim(models.alias) = trim(COALESCE(json_extract(models.metadata_json, '$.name'), ''))
			   THEN excluded.alias
			   ELSE models.alias
			 END`,
			id, alias, primary, proj, total, md.Quantization, md.Architecture,
			int64(md.Parameters), int(md.ContextLength), string(metaJSON), now(), now())
		if err != nil {
			l.log.Warn("upsert model failed", "path", primary, "err", err)
			continue
		}
		_, _ = l.db.Exec(`DELETE FROM model_files WHERE model_id = ?`, id)
		for i, f := range files {
			role := "shard"
			if i == 0 {
				role = "primary"
			}
			_, _ = l.db.Exec(`INSERT INTO model_files(id,model_id,path,role,size_bytes) VALUES (?,?,?,?,?)`,
				uuid.NewString(), id, f.path, role, f.size)
		}
		if proj != "" {
			_, _ = l.db.Exec(`INSERT INTO model_files(id,model_id,path,role,size_bytes) VALUES (?,?,?,'projector',?)`,
				uuid.NewString(), id, proj, projectors[filepath.Dir(primary)].size)
		}
		count++
	}

	// Diffusion checkpoints: one library row per weight file (no GGUF
	// parse — sd.cpp reads safetensors/ckpt directly). Filename + size is
	// the identity; modality + diffusion kind flow into metadata_json so
	// the load dialog and Image Studio can branch on them.
	for _, cp := range checkpoints {
		id := stableID(cp.path)
		alias := diffusionAlias(cp.path)
		kind := diffusionKindFor(cp.path)
		metaJSON, _ := json.Marshal(map[string]any{
			"name": alias, "modality": "diffusion", "diffusion_kind": kind,
			"is_diffusion": false, // GGUF block-diffusion LM flag; checkpoints use modality
		})
		_, err = l.db.Exec(`INSERT INTO models
			(id,alias,primary_path,projector_path,size_bytes,quantization,architecture,parameters,
			 context_length,metadata_json,created_at,updated_at)
			VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
			ON CONFLICT(id) DO UPDATE SET
			 primary_path=excluded.primary_path,
			 size_bytes=excluded.size_bytes,
			 metadata_json=excluded.metadata_json,
			 updated_at=excluded.updated_at,
			 alias=CASE
			   WHEN length(trim(models.alias)) < 4
			     OR lower(trim(models.alias)) IN ('model','gguf','untitled','unknown','none')
			   THEN excluded.alias
			   ELSE models.alias
			 END`,
			id, alias, cp.path, "", cp.size, "", "stable-diffusion.cpp", 0,
			0, string(metaJSON), now(), now())
		if err != nil {
			l.log.Warn("upsert diffusion checkpoint failed", "path", cp.path, "err", err)
			continue
		}
		_, _ = l.db.Exec(`DELETE FROM model_files WHERE model_id = ?`, id)
		_, _ = l.db.Exec(`INSERT INTO model_files(id,model_id,path,role,size_bytes) VALUES (?,?,?,?,?)`,
			uuid.NewString(), id, cp.path, "primary", cp.size)
		// Attach a same-directory VAE sidecar when present (sd.cpp --vae).
		if vae := diffusionVAESidecar(cp.path); vae != "" {
			if st, err := os.Stat(vae); err == nil {
				_, _ = l.db.Exec(`INSERT INTO model_files(id,model_id,path,role,size_bytes) VALUES (?,?,?,?,?)`,
					uuid.NewString(), id, vae, "vae", st.Size())
			}
		}
		count++
	}

	// Remove DB rows whose primary file vanished, or which now classify as
	// pipeline components / non-standalone shards (a VAE or text encoder
	// previously imported as a standalone generator).
	rows, err := l.db.Query(`SELECT id, primary_path FROM models`)
	if err == nil {
		defer rows.Close()
		type row struct{ id, p string }
		var stale []row
		for rows.Next() {
			var r row
			if rows.Scan(&r.id, &r.p) == nil {
				if _, err := os.Stat(r.p); os.IsNotExist(err) {
					stale = append(stale, r)
					continue
				}
				if isPipelineComponentFile(r.p) {
					stale = append(stale, r)
				}
			}
		}
		for _, s := range stale {
			_, _ = l.db.Exec(`DELETE FROM model_files WHERE model_id = ?`, s.id)
			_, _ = l.db.Exec(`DELETE FROM models WHERE id = ?`, s.id)
		}
	}

	if l.events != nil {
		l.events.Publish("library.scanned", map[string]any{"models": count})
	}
	return count, nil
}

// stableID derives a collision-resistant ID from the path (stable across
// rescans, so settings survive).
func stableID(path string) string {
	return uuid.NewSHA1(uuid.NameSpaceURL, []byte("openinfer-model:"+filepath.Clean(path))).String()
}

// diffusionAlias derives a display name for a checkpoint file.
func diffusionAlias(path string) string {
	base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	base = strings.ReplaceAll(base, "_", " ")
	base = strings.ReplaceAll(base, "-", " ")
	base = strings.Join(strings.Fields(base), " ")
	if base == "" {
		return filepath.Base(path)
	}
	return base
}

// diffusionKindFor says whether a checkpoint file is an image or a video
// generator: what the download recorded, else its tensors, else its name.
func diffusionKindFor(path string) string {
	if k := sdmodel.DeclaredKind(path); k != "" {
		return k
	}
	if tensors, err := sdmodel.TensorNames(path); err == nil && len(tensors) > 0 {
		if k := sdmodel.DiffusionKind(tensors); k == "image" || k == "video" {
			return k
		}
	}
	return diffusionKindHint(path)
}

// videoHints are name fragments of video generators.
var videoHints = []string{"wan", "ltx", "hunyuanvideo", "hunyuan-video", "minimax", "mochi", "cogvideo", "svd", "animatediff", "vid", "video"}

// diffusionKindHint guesses image vs video from the checkpoint filename and,
// for a managed download, its <owner>--<repo> folder. Library rows store this
// as metadata_json.diffusion_kind; the sd-server capability document is
// authoritative at generate time.
func diffusionKindHint(path string) string {
	names := []string{strings.ToLower(filepath.Base(path))}
	for _, seg := range strings.Split(strings.ToLower(filepath.ToSlash(path)), "/") {
		if strings.Contains(seg, "--") {
			names = append(names, seg)
		}
	}
	for _, lower := range names {
		for _, h := range videoHints {
			if strings.Contains(lower, h) {
				return "video"
			}
		}
	}
	return "image"
}

// diffusionQuantFromName extracts a trailing quant token (Q6_K, Q4_K_M,
// F16, …) from a checkpoint filename for Library tags. SD-GGUF conversions
// ship no general.file_type KV, so this keeps quant tags populated.
func diffusionQuantFromName(path string) string {
	base := filepath.Base(path)
	if m := aliasQuantRe.FindStringSubmatch(base); len(m) == 2 {
		return strings.ToUpper(m[1])
	}
	return ""
}

// diffusionTensorNames returns tensor names for a GGUF so KV-less SD-GGUF
// conversions can be flagged. Only the table is read; payloads untouched.
// Failures return nil — callers fall back to filename signals.
func diffusionTensorNames(path string) []string {
	tensors, _, err := gguf.ListTensors(path)
	if err != nil || len(tensors) == 0 {
		return nil
	}
	names := make([]string, 0, len(tensors))
	for _, t := range tensors {
		names = append(names, t.Name)
	}
	return names
}

// diffusionFamilyKind guesses image vs video for a GGUF from family filename
// tokens (Qwen-Image, Wan, …). Tensor evidence is preferred when available;
// this keeps a kind label on rows whose tensor table could not be read.
func diffusionFamilyKind(path, name string) string {
	blob := strings.ToLower(strings.TrimSpace(name) + " " + filepath.Base(path) + " " + filepath.Dir(path))
	for _, h := range []string{
		"wan2", "wan-2", "wanx", "ltx", "hunyuanvideo", "hunyuan-video",
		"minimax", "hailuo", "mochi", "cogvideo", "text-to-video", "image-to-video",
		"video-to-video", "svd", "animatediff", "motion-module", "motion_module",
	} {
		if strings.Contains(blob, h) {
			return "video"
		}
	}
	for _, h := range []string{
		"stable-diffusion", "stable_diffusion", "sdxl", "sd-xl", "sd1.", "sd-1.",
		"sd2.", "sd-2.", "sd3", "sd-3", "sdxl-turbo", "sd-turbo",
		"flux", "chroma", "qwen-image", "qwen_image", "z-image", "ideogram", "krea",
	} {
		if strings.Contains(blob, h) {
			return "image"
		}
	}
	return ""
}

// diffusionFamilyName returns a short family label ("FLUX", "Qwen-Image",
// "SDXL", …) for tags, or "" when unknown.
func diffusionFamilyName(path, name string) string {
	blob := strings.ToLower(strings.TrimSpace(name) + " " + filepath.Base(path))
	fams := []struct{ token, label string }{
		{"qwen-image", "Qwen-Image"}, {"qwen_image", "Qwen-Image"},
		{"flux", "FLUX"}, {"stable-diffusion-xl", "SDXL"}, {"stable_diffusion_xl", "SDXL"},
		{"sdxl", "SDXL"}, {"stable-diffusion", "SD"}, {"stable_diffusion", "SD"},
		{"sd3", "SD3"}, {"sd-3", "SD3"}, {"sd2.", "SD2"}, {"sd-2.", "SD2"},
		{"sd1.", "SD1"}, {"sd-1.", "SD1"}, {"chroma", "Chroma"},
		{"z-image", "Z-Image"}, {"ideogram", "Ideogram"}, {"krea", "Krea"},
		{"wan2", "Wan"}, {"wan-2", "Wan"}, {"wanx", "Wan"}, {"ltx", "LTX"},
		{"hunyuanvideo", "HunyuanVideo"}, {"hunyuan-video", "HunyuanVideo"},
		{"minimax", "MiniMax"}, {"hailuo", "MiniMax"}, {"mochi", "Mochi"},
		{"cogvideo", "CogVideo"}, {"svd", "SVD"}, {"animatediff", "AnimateDiff"},
		{"controlnet", "ControlNet"},
	}
	for _, f := range fams {
		if strings.Contains(blob, f.token) {
			return f.label
		}
	}
	return ""
}

// diffusionVAESidecar returns a same-directory VAE file for a checkpoint,
// or "" when none is present.
func diffusionVAESidecar(checkpointPath string) string {
	dir := filepath.Dir(checkpointPath)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		lower := strings.ToLower(e.Name())
		if IsDiffusionWeightPath(e.Name()) &&
			(strings.Contains(lower, "vae") || strings.Contains(lower, "taesd") || strings.Contains(lower, "tae")) {
			return filepath.Join(dir, e.Name())
		}
	}
	return ""
}

// IsDiffusionModel reports whether a library model is an sd.cpp image/video
// target: a safetensors checkpoint row (modality=diffusion), a GGUF with an
// SD family/kind label, or a GGUF with SD-GGUF transformer signatures.
// Block-diffusion LMs (DiffusionGemma, is_diffusion without any SD family or
// kind label) are chat models and explicitly excluded — they load via the
// LLM path, not sd-server.
func IsDiffusionModel(m Model) bool {
	var meta struct {
		Modality string `json:"modality"`
		IsDiff   bool   `json:"is_diffusion"`
		SDKind   string `json:"diffusion_kind"`
		SDFam    string `json:"sd_family"`
	}
	if err := json.Unmarshal(m.Metadata, &meta); err == nil {
		if meta.Modality == "diffusion" {
			return true
		}
		if meta.SDKind != "" || meta.SDFam != "" {
			return true
		}
		if meta.IsDiff {
			return false
		}
	}
	if IsDiffusionWeightPath(m.PrimaryPath) {
		return true
	}
	// Path fallback for rows scanned before tensor-signature support.
	if diffusionFamilyKind(m.PrimaryPath, "") != "" {
		return true
	}
	return false
}

// DiffusionKind returns the stored image|video hint for a diffusion model.
func DiffusionKind(m Model) string {
	var meta struct {
		Kind  string `json:"diffusion_kind"`
		SDFam string `json:"sd_family"`
	}
	if err := json.Unmarshal(m.Metadata, &meta); err == nil && meta.Kind != "" {
		return meta.Kind
	}
	if k := diffusionFamilyKind(m.PrimaryPath, ""); k != "" {
		return k
	}
	return diffusionKindHint(m.PrimaryPath)
}

// DiffusionFamily returns the short family label ("FLUX", "Qwen-Image", …).
func DiffusionFamily(m Model) string {
	var meta struct {
		Fam string `json:"sd_family"`
	}
	if err := json.Unmarshal(m.Metadata, &meta); err == nil && meta.Fam != "" {
		return meta.Fam
	}
	return diffusionFamilyName(m.PrimaryPath, "")
}

// List returns all models, favorites first.
func (l *Library) List() ([]Model, error) {
	rows, err := l.db.Query(`SELECT id,alias,favorite,notes,primary_path,projector_path,size_bytes,
		quantization,architecture,parameters,context_length,metadata_json,source_repo,
		pinned_runtime,pinned_backend,last_loaded_at,last_runtime,last_result,created_at
		FROM models ORDER BY favorite DESC, alias COLLATE NOCASE`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Model
	for rows.Next() {
		var m Model
		var fav int
		var meta string
		if err := rows.Scan(&m.ID, &m.Alias, &fav, &m.Notes, &m.PrimaryPath, &m.ProjectorPath,
			&m.SizeBytes, &m.Quantization, &m.Architecture, &m.Parameters, &m.ContextLength,
			&meta, &m.SourceRepo, &m.PinnedRuntime, &m.PinnedBackend, &m.LastLoadedAt,
			&m.LastRuntime, &m.LastResult, &m.CreatedAt); err != nil {
			return nil, err
		}
		m.Favorite = fav == 1
		m.Metadata = json.RawMessage(meta)
		var mm struct {
			Modality string `json:"modality"`
		}
		if err := json.Unmarshal(m.Metadata, &mm); err == nil && mm.Modality != "" {
			m.Modality = mm.Modality
		} else if IsDiffusionWeightPath(m.PrimaryPath) {
			m.Modality = "diffusion"
		} else {
			m.Modality = "llm"
		}
		out = append(out, m)
	}
	for i := range out {
		fs, _ := l.filesOf(out[i].ID)
		out[i].Files = fs
		out[i].UISummary = ComputeUISummary(out[i])
	}
	return out, nil
}

// Get returns one model.
func (l *Library) Get(id string) (*Model, error) {
	all, err := l.List()
	if err != nil {
		return nil, err
	}
	for i := range all {
		if all[i].ID == id {
			return &all[i], nil
		}
	}
	return nil, fmt.Errorf("model %s not found", id)
}

func (l *Library) filesOf(id string) ([]string, error) {
	rows, err := l.db.Query(`SELECT path FROM model_files WHERE model_id = ? ORDER BY rowid`, id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var p string
		if rows.Scan(&p) == nil {
			out = append(out, p)
		}
	}
	return out, nil
}

// Update edits mutable model fields.
func (l *Library) Update(id string, alias *string, favorite *bool, notes *string,
	pinnedRuntime *string, pinnedBackend *string) error {
	m, err := l.Get(id)
	if err != nil {
		return err
	}
	if alias != nil {
		a := strings.TrimSpace(*alias)
		if a == "" {
			return ErrEmptyDisplayName
		}
		alias = &a
	} else {
		alias = &m.Alias
	}
	fav := m.Favorite
	if favorite != nil {
		fav = *favorite
	}
	if notes == nil {
		notes = &m.Notes
	}
	if pinnedRuntime == nil {
		pinnedRuntime = &m.PinnedRuntime
	}
	if pinnedBackend == nil {
		pinnedBackend = &m.PinnedBackend
	}
	fi := 0
	if fav {
		fi = 1
	}
	_, err = l.db.Exec(`UPDATE models SET alias=?, favorite=?, notes=?, pinned_runtime=?,
		pinned_backend=?, updated_at=? WHERE id=?`,
		*alias, fi, *notes, *pinnedRuntime, *pinnedBackend, now(), id)
	if err != nil {
		return err
	}
	if l.events != nil {
		l.events.Publish("library.model_updated", map[string]any{
			"id": id, "alias": *alias,
		})
	}
	return nil
}

// AdoptQuantized stamps a freshly quantized GGUF in the library: display
// name is the source alias plus the new quant level, and source_repo /
// runtime pins are copied from the model that was quantized.
func (l *Library) AdoptQuantized(id, srcAlias, ftype string, inherit *Model) (string, error) {
	if id == "" {
		return "", fmt.Errorf("missing model id")
	}
	m, err := l.Get(id)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(srcAlias) == "" {
		srcAlias = m.Alias
	}
	alias := QuantizedAlias(srcAlias, ftype)
	pinRT, pinBE := m.PinnedRuntime, m.PinnedBackend
	if inherit != nil {
		if pinRT == "" {
			pinRT = inherit.PinnedRuntime
		}
		if pinBE == "" {
			pinBE = inherit.PinnedBackend
		}
	}
	if err := l.Update(id, &alias, nil, nil, &pinRT, &pinBE); err != nil {
		return "", err
	}
	repo := m.SourceRepo
	if inherit != nil && repo == "" && inherit.SourceRepo != "" {
		repo = inherit.SourceRepo
	}
	if repo == "" {
		repo = "local/" + safeImportName(alias+".gguf")
	}
	q := strings.TrimSpace(ftype)
	if q == "" {
		q = m.Quantization
	}
	_, err = l.db.Exec(`UPDATE models SET source_repo=?, quantization=?, updated_at=? WHERE id=?`,
		repo, q, now(), id)
	if l.events != nil {
		l.events.Publish("library.model_imported", map[string]any{
			"id": id, "alias": alias, "quantization": q, "source": "quantize",
		})
	}
	return alias, err
}

// RecordLoad stores the outcome of a load attempt.
func (l *Library) RecordLoad(id, runtimeID, result string) {
	_, _ = l.db.Exec(`UPDATE models SET last_loaded_at=?, last_runtime=?, last_result=? WHERE id=?`,
		now(), runtimeID, result, id)
	_, _ = l.db.Exec(`INSERT INTO model_runtime_history(id,model_id,runtime_id,result,created_at)
		VALUES (?,?,?,?,?)`, uuid.NewString(), id, runtimeID, result, now())
}

// Delete removes a model from the library. When deleteFiles is true, files
// are removed only if they live inside the managed models directory — the
// API layer confirms with the user and passes the exact paths first.
func (l *Library) Delete(id string, deleteFiles bool) ([]string, error) {
	m, err := l.Get(id)
	if err != nil {
		return nil, err
	}
	removed := []string{}
	if deleteFiles {
		managedClean := filepath.Clean(l.managed)
		for _, f := range m.Files {
			cf := filepath.Clean(f)
			if !strings.HasPrefix(cf, managedClean+string(os.PathSeparator)) {
				return removed, fmt.Errorf("refusing to delete file outside managed directory: %s", cf)
			}
		}
		for _, f := range m.Files {
			if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
				return removed, fmt.Errorf("deleting %s: %w", f, err)
			}
			removed = append(removed, f)
		}
		// Best-effort: prune empty group/repo dirs left by an import/download.
		pruneEmptyParents(m.PrimaryPath, managedClean)
	}
	_, err = l.db.Exec(`DELETE FROM models WHERE id = ?`, id)
	return removed, err
}

func pruneEmptyParents(filePath, stopAt string) {
	dir := filepath.Dir(filePath)
	stopAt = filepath.Clean(stopAt)
	for {
		clean := filepath.Clean(dir)
		if clean == stopAt || !strings.HasPrefix(clean, stopAt+string(os.PathSeparator)) {
			return
		}
		entries, err := os.ReadDir(clean)
		if err != nil || len(entries) > 0 {
			return
		}
		if err := os.Remove(clean); err != nil {
			return
		}
		dir = filepath.Dir(clean)
	}
}

// ImportFile copies a model from disk into the managed models directory
// (same ownership model as Hugging Face downloads), then rescans the
// library. GGUF files copy with sibling split shards and an mmproj;
// diffusion checkpoints (.safetensors/.ckpt/.pt) copy with a same-directory
// VAE sidecar. The original path is left untouched.
//
// Layout: <managed>/local--<SafeName>/files/<basename>
//
// Files already inside the managed tree are registered in place (no copy).
func (l *Library) ImportFile(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	st, err := os.Stat(abs)
	if err != nil || st.IsDir() {
		return "", fmt.Errorf("invalid model path %q", abs)
	}
	lower := strings.ToLower(abs)
	isGGUF := strings.HasSuffix(lower, ".gguf")
	isDiffusion := IsDiffusionWeightPath(abs)
	if !isGGUF && !isDiffusion {
		return "", fmt.Errorf("not a GGUF or diffusion checkpoint file: %s", abs)
	}
	if isGGUF {
		if _, err := gguf.ParseFile(abs); err != nil {
			return "", fmt.Errorf("not a readable GGUF model: %w", err)
		}
	} else {
		// Diffusion checkpoints: header sniff instead of a GGUF parse.
		// safetensors = 8-byte LE length + JSON header; ckpt/pt = pickle
		// or zip container. Zero-byte and text files are rejected.
		if st.Size() <= 0 {
			return "", fmt.Errorf("not a readable diffusion checkpoint: %s is empty", abs)
		}
	}

	managedClean := filepath.Clean(l.managed)
	if strings.HasPrefix(filepath.Clean(abs), managedClean+string(os.PathSeparator)) {
		if _, err := l.Scan(); err != nil {
			return "", err
		}
		return stableID(abs), nil
	}

	sources, err := importBundle(abs)
	if err != nil {
		return "", err
	}

	repoName := safeImportName(filepath.Base(abs))
	destDir := filepath.Join(l.managed, "local--"+repoName, "files")
	if conflict, err := destConflict(destDir, sources); err != nil {
		return "", err
	} else if conflict {
		repoName = repoName + "-" + uuid.NewString()[:8]
		destDir = filepath.Join(l.managed, "local--"+repoName, "files")
	}
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return "", err
	}

	var primaryDest string
	for _, src := range sources {
		dest := filepath.Join(destDir, filepath.Base(src))
		if err := copyFile(src, dest); err != nil {
			return "", fmt.Errorf("copying %s: %w", filepath.Base(src), err)
		}
		if filepath.Clean(src) == filepath.Clean(abs) {
			primaryDest = dest
		}
	}
	if primaryDest == "" {
		primaryDest = filepath.Join(destDir, filepath.Base(abs))
	}

	id := stableID(primaryDest)
	if _, err := l.Scan(); err != nil {
		return "", err
	}
	// Scan may pick a different primary among split shards; resolve by path.
	if _, err := l.Get(id); err != nil {
		if resolved := l.idForPath(primaryDest); resolved != "" {
			id = resolved
		} else {
			return "", fmt.Errorf("imported file was not registered by library scan")
		}
	}
	// Stamp source after scan so ON CONFLICT does not wipe it.
	_, _ = l.db.Exec(`UPDATE models SET source_repo = ? WHERE id = ?`, "local/"+repoName, id)
	if l.events != nil {
		l.events.Publish("library.model_imported", map[string]any{
			"id": id, "path": primaryDest, "source": abs,
		})
	}
	return id, nil
}

// IDForPath returns the library id whose primary, projector, or shard path
// matches path, or "" if none.
func (l *Library) IDForPath(path string) string {
	return l.idForPath(path)
}

func (l *Library) idForPath(path string) string {
	want := filepath.Clean(path)
	all, err := l.List()
	if err != nil {
		return ""
	}
	for _, m := range all {
		if filepath.Clean(m.PrimaryPath) == want || filepath.Clean(m.ProjectorPath) == want {
			return m.ID
		}
		for _, f := range m.Files {
			if filepath.Clean(f) == want {
				return m.ID
			}
		}
	}
	return ""
}

// SetSourceRepo stamps the Hugging Face id (or local/…) after Scan, which
// otherwise leaves source_repo empty on upsert.
func (l *Library) SetSourceRepo(id, repo string) error {
	if id == "" {
		return fmt.Errorf("missing model id")
	}
	_, err := l.db.Exec(`UPDATE models SET source_repo=?, updated_at=? WHERE id=?`, repo, now(), id)
	return err
}

// SetAlias overwrites the display name after convert/import.
func (l *Library) SetAlias(id, alias string) error {
	id = strings.TrimSpace(id)
	alias = strings.TrimSpace(alias)
	if id == "" || alias == "" {
		return fmt.Errorf("missing model id or alias")
	}
	_, err := l.db.Exec(`UPDATE models SET alias=?, updated_at=? WHERE id=?`, alias, now(), id)
	return err
}

// HighPrecisionFromRepo returns a library F32/F16/BF16 (else Q8) whose
// source_repo matches the Hugging Face id. Files whose tokenizer length,
// vocab_size, and embedding/output rows disagree are skipped so from-HF
// reconverts instead of feeding llama.cpp a GGUF it will reject.
func (l *Library) HighPrecisionFromRepo(repo string) *Model {
	repo = strings.TrimSpace(repo)
	if repo == "" {
		return nil
	}
	all, err := l.List()
	if err != nil {
		return nil
	}
	var q8 *Model
	for i := range all {
		m := &all[i]
		if m.SourceRepo != repo {
			continue
		}
		q := strings.ToUpper(strings.TrimSpace(m.Quantization))
		q = strings.TrimPrefix(q, "UD-")
		q = strings.TrimPrefix(q, "OID-")
		switch q {
		case "F32", "F16", "BF16":
			if gguf.CheckVocabLayout(m.PrimaryPath) != nil {
				continue
			}
			return m
		case "Q8_0", "":
			if q8 == nil && gguf.CheckVocabLayout(m.PrimaryPath) == nil {
				q8 = m
			}
		}
	}
	return q8
}

// importBundle returns the selected model plus its companions: same-stem
// split shards and an mmproj sibling for GGUF; a same-directory VAE sidecar
// for diffusion checkpoints.
func importBundle(primary string) ([]string, error) {
	if IsDiffusionWeightPath(primary) {
		out := []string{primary}
		if vae := diffusionVAESidecar(primary); vae != "" {
			out = append(out, vae)
		}
		sort.Strings(out)
		return out, nil
	}
	dir := filepath.Dir(primary)
	base := filepath.Base(primary)
	lower := strings.ToLower(base)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return []string{primary}, nil
	}

	stem := primary
	if splitSuffix.MatchString(stem) {
		stem = splitSuffix.ReplaceAllString(stem, "")
	} else {
		stem = strings.TrimSuffix(stem, filepath.Ext(stem))
	}
	stemBase := filepath.Base(stem)

	out := []string{primary}
	seen := map[string]bool{filepath.Clean(primary): true}
	var mmproj string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		nlower := strings.ToLower(name)
		if !strings.HasSuffix(nlower, ".gguf") {
			continue
		}
		full := filepath.Join(dir, name)
		if seen[filepath.Clean(full)] {
			continue
		}
		if strings.Contains(nlower, "mmproj") || strings.Contains(nlower, "mm-proj") {
			if !strings.Contains(lower, "mmproj") && !strings.Contains(lower, "mm-proj") {
				mmproj = full
			}
			continue
		}
		candStem := full
		if splitSuffix.MatchString(candStem) {
			candStem = splitSuffix.ReplaceAllString(candStem, "")
		} else {
			candStem = strings.TrimSuffix(candStem, filepath.Ext(candStem))
		}
		if filepath.Base(candStem) == stemBase {
			out = append(out, full)
			seen[filepath.Clean(full)] = true
		}
	}
	if mmproj != "" {
		out = append(out, mmproj)
	}
	sort.Strings(out)
	return out, nil
}

func safeImportName(filename string) string {
	base := strings.TrimSuffix(filename, filepath.Ext(filename))
	base = aliasSplitRe.ReplaceAllString(base, "")
	base = strings.TrimSpace(base)
	if base == "" {
		base = "model"
	}
	repl := strings.NewReplacer("/", "-", "\\", "-", "..", "", " ", "-", "\t", "-")
	base = repl.Replace(base)
	base = regexp.MustCompile(`[^A-Za-z0-9._-]+`).ReplaceAllString(base, "-")
	base = regexp.MustCompile(`-{2,}`).ReplaceAllString(base, "-")
	base = strings.Trim(base, ".-_")
	if base == "" {
		base = "model"
	}
	if len(base) > 80 {
		base = base[:80]
	}
	return base
}

func destConflict(destDir string, sources []string) (bool, error) {
	for _, src := range sources {
		dest := filepath.Join(destDir, filepath.Base(src))
		st, err := os.Stat(dest)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return false, err
		}
		sst, err := os.Stat(src)
		if err != nil {
			return false, err
		}
		if st.Size() != sst.Size() {
			return true, nil
		}
	}
	return false, nil
}

func copyFile(src, dst string) error {
	if filepath.Clean(src) == filepath.Clean(dst) {
		return nil
	}
	if st, err := os.Stat(dst); err == nil {
		sst, serr := os.Stat(src)
		if serr == nil && st.Size() == sst.Size() {
			return nil // identical-sized file already present
		}
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".copying"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}
