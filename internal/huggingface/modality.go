package huggingface

import (
	"path/filepath"
	"strings"

	"github.com/openinfer/openinfer-studio/internal/gguf"
)

// DetectModalities infers audio / vision capabilities from Hugging Face
// pipeline tags, repo tags, repository id heuristics, and optional file
// paths (siblings / tree). Returns a stable ordered slice: "audio" and/or
// "vision". Empty means unknown (text-only or insufficient signals).
// Speculative draft / speculator repos are never labeled multimodal — they
// are companions to a target model, not chat models.
//
// Name heuristics alone never claim audio for broad families (e.g. gemma-4):
// those need an mmproj (or an audio pipeline/tag) before audio is advertised.
func DetectModalities(repoID, pipelineTag string, tags []string, filePaths []string) []string {
	lowerID := strings.ToLower(repoID)
	if isDraftOnlyPackage(lowerID, filePaths) {
		return nil
	}
	lowerPipe := strings.ToLower(pipelineTag)
	tagSet := map[string]bool{}
	for _, t := range tags {
		tagSet[strings.ToLower(t)] = true
	}

	audio, vision := false, false
	hasMmproj := false
	audioFileHint, visionFileHint := false, false
	for _, p := range filePaths {
		base := strings.ToLower(filepath.Base(p))
		if strings.Contains(base, "mmproj") || strings.Contains(base, "mm-proj") ||
			strings.Contains(base, "projector") {
			hasMmproj = true
			continue
		}
		if ok, _ := gguf.LooksLikeSpeculativeDraftName(base); ok {
			continue
		}
		if fileSuggestsAudio(base) {
			audioFileHint = true
		}
		if fileSuggestsVision(base) {
			visionFileHint = true
		}
	}

	switch lowerPipe {
	case "audio-text-to-text", "automatic-speech-recognition":
		audio = true
	case "image-text-to-text", "image-to-text", "visual-question-answering":
		vision = true
	case "any-to-any":
		audio, vision = true, true
	}

	for _, t := range []string{
		"audio-text-to-text", "automatic-speech-recognition", "speech-to-text",
	} {
		if tagSet[t] {
			audio = true
		}
	}
	for _, t := range []string{
		"image-text-to-text", "image-to-text", "visual-question-answering",
	} {
		if tagSet[t] {
			vision = true
		}
	}
	if tagSet["any-to-any"] {
		audio, vision = true, true
	}

	// Specific audio model families — many ggml-org audio GGUFs lack pipeline tags.
	for _, h := range []string{
		"ultravox", "voxtral", "qwen3-asr", "qwen2-audio", "whisper",
		"seallm-audio", "glm-asr", "lfm2-audio", "lfm2.5-audio",
	} {
		if strings.Contains(lowerID, h) {
			audio = true
		}
	}
	// Token-bounded omni (avoid matching unrelated substrings).
	if containsToken(lowerID, "omni") {
		audio, vision = true, true
	}

	for _, h := range []string{
		"llava", "vision", "-vl-", "-vl_", "pixtral", "internvl",
		"moondream", "smolvlm", "minicpm-v", "qwen2-vl", "qwen2.5-vl",
	} {
		if strings.Contains(lowerID, h) {
			vision = true
		}
	}

	// File evidence: mmproj implies at least vision unless audio-only names.
	if hasMmproj {
		if audioFileHint {
			audio = true
		}
		if visionFileHint || !audio {
			vision = true
		}
		// Official Gemma 4 mmproj ships both encoders; only claim when a
		// projector is actually present (text-only gemma-4 quants stay plain).
		if strings.Contains(lowerID, "gemma-4") || strings.Contains(lowerID, "gemma4") {
			audio, vision = true, true
		}
	}

	if audioFileHint {
		audio = true
	}

	// Generic "multimodal" tag alone is not enough to claim audio.
	if tagSet["multimodal"] && !audio && !vision {
		vision = true
	}

	out := make([]string, 0, 2)
	if audio {
		out = append(out, "audio")
	}
	if vision {
		out = append(out, "vision")
	}
	return out
}

func fileSuggestsAudio(base string) bool {
	for _, h := range []string{
		"ultravox", "voxtral", "whisper", "qwen2-audio", "qwen3-asr",
		"seallm-audio", "-asr-", "_asr_", "-audio-", "_audio_",
		"-omni-", "_omni_", "omni-",
	} {
		if strings.Contains(base, h) {
			return true
		}
	}
	return containsToken(base, "asr") || containsToken(base, "audio") || containsToken(base, "omni")
}

func fileSuggestsVision(base string) bool {
	for _, h := range []string{"llava", "vision", "vl-", "pixtral", "internvl", "smolvlm", "minicpm"} {
		if strings.Contains(base, h) {
			return true
		}
	}
	return false
}

// containsToken reports whether needle appears as a path/id token bounded by
// non-alphanumeric characters (or string edges).
func containsToken(s, needle string) bool {
	if needle == "" || !strings.Contains(s, needle) {
		return false
	}
	for i := 0; i+len(needle) <= len(s); i++ {
		if s[i:i+len(needle)] != needle {
			continue
		}
		leftOK := i == 0 || !isASCIIAlnum(s[i-1])
		rightOK := i+len(needle) == len(s) || !isASCIIAlnum(s[i+len(needle)])
		if leftOK && rightOK {
			return true
		}
	}
	return false
}

func isASCIIAlnum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z')
}

func isDraftOnlyPackage(lowerID string, filePaths []string) bool {
	trunks, drafts := 0, 0
	for _, p := range filePaths {
		base := strings.ToLower(filepath.Base(p))
		if !strings.HasSuffix(base, ".gguf") {
			continue
		}
		if strings.Contains(base, "mmproj") || strings.Contains(base, "mm-proj") ||
			strings.Contains(base, "projector") {
			continue
		}
		if ok, _ := gguf.LooksLikeSpeculativeDraftName(base); ok {
			drafts++
			continue
		}
		trunks++
	}
	if trunks > 0 {
		return false
	}
	if drafts > 0 {
		return true
	}
	return repoIDLooksLikeDraftPackage(lowerID)
}

func repoIDLooksLikeDraftPackage(lowerID string) bool {
	name := lowerID
	if _, n, ok := strings.Cut(lowerID, "/"); ok {
		name = n
	}
	if ok, _ := gguf.LooksLikeSpeculativeDraftName(name + ".gguf"); ok {
		return true
	}
	if mtpSidecarInPath(lowerID) {
		return true
	}
	for _, h := range []string{
		"speculator", "eagle3", "eagle-3", "dflash", "d-flash", "dspark", "d-spark",
		"spec-draft", "draft-model",
	} {
		if containsToken(name, h) || containsToken(lowerID, h) {
			return true
		}
	}
	return false
}

// DetectEmbedding reports Hugging Face Discover signals for dedicated
// embedding / reranker models. Returns "" | "embedding" | "reranker".
// Local library scan remains authoritative after download.
func DetectEmbedding(repoID, pipelineTag string, tags []string, filePaths []string) string {
	lowerID := strings.ToLower(strings.TrimSpace(repoID))
	lowerPipe := strings.ToLower(strings.TrimSpace(pipelineTag))
	if isDraftOnlyPackage(lowerID, filePaths) {
		return ""
	}

	rerank := false
	embed := false

	switch lowerPipe {
	case "feature-extraction", "sentence-similarity":
		embed = true
	case "text-ranking", "text-classification":
		// Only treat as reranker when name/tags also suggest it.
	}

	for _, t := range tags {
		lt := strings.ToLower(strings.TrimSpace(t))
		switch lt {
		case "feature-extraction", "sentence-similarity", "embeddings", "embedding":
			embed = true
		case "reranker", "rerank", "text-ranking":
			rerank = true
		}
	}

	blob := lowerID
	for _, p := range filePaths {
		blob += " " + strings.ToLower(filepath.Base(p))
	}
	if strings.Contains(blob, "rerank") {
		rerank = true
	}
	for _, h := range []string{
		"embeddinggemma", "qwen3-embedding", "qwen2-embedding",
		"nomic-embed", "snowflake-arctic-embed", "jina-embeddings",
		"jina-embed", "mxbai-embed", "bge-", "e5-", "gte-",
		"-embed-", "_embed_", "-embedding", "_embedding",
	} {
		if strings.Contains(blob, h) {
			embed = true
			break
		}
	}
	// Conservative: bare "embed" token in repo name (not "embedding" already).
	if !embed && (containsToken(lowerID, "embed") || containsToken(lowerID, "embedding")) {
		embed = true
	}

	if rerank {
		return "reranker"
	}
	if embed {
		return "embedding"
	}
	return ""
}

// DetectDraftSidecar reports a speculative sidecar present in a Hugging Face
// repo (dflash / eagle3 / dspark / mtp-draft / draft). Mixed VL + drafter
// packages still return the sidecar kind — they are not draft-only.
func DetectDraftSidecar(repoID string, tags []string, filePaths []string) string {
	seen := map[gguf.SpecType]bool{}
	for _, p := range filePaths {
		base := strings.ToLower(filepath.Base(p))
		if !strings.HasSuffix(base, ".gguf") {
			continue
		}
		if strings.Contains(base, "mmproj") || strings.Contains(base, "mm-proj") ||
			strings.Contains(base, "projector") {
			continue
		}
		if ok, st := gguf.LooksLikeSpeculativeDraftName(base); ok {
			seen[st] = true
		}
	}
	for _, st := range []gguf.SpecType{
		gguf.SpecDFlash, gguf.SpecEagle3, gguf.SpecDSpark, gguf.SpecMTP, gguf.SpecSimple,
	} {
		if seen[st] {
			return gguf.SpecShortLabel(st)
		}
	}
	if len(filePaths) == 0 && repoIDLooksLikeDraftPackage(strings.ToLower(repoID)) {
		if ok, st := gguf.LooksLikeSpeculativeDraftName(strings.ToLower(repoID) + ".gguf"); ok {
			return gguf.SpecShortLabel(st)
		}
		lower := strings.ToLower(repoID)
		switch {
		case containsToken(lower, "dflash") || containsToken(lower, "d-flash"):
			return "dflash"
		case containsToken(lower, "eagle3") || containsToken(lower, "eagle-3"):
			return "eagle3"
		case containsToken(lower, "dspark"):
			return "dspark"
		}
	}
	_ = tags
	return ""
}

// FileMTP classifies a single GGUF path for Discover grouping.
// Returns "" | "mtp" | "mtp-draft".
func FileMTP(path string) string {
	base := strings.ToLower(filepath.Base(path))
	if strings.HasPrefix(base, "mtp-") {
		return "mtp-draft"
	}
	if containsMTPToken(base) {
		return "mtp"
	}
	return ""
}

// DetectMTP reports Hugging Face Discover signals for Multi-Token Prediction.
// Returns "" (none), "mtp" (fused trunk / MTP GGUF), or "mtp-draft" (sidecar).
// This is name/tag heuristics only — library rows use real GGUF nextn metadata.
func DetectMTP(repoID string, tags []string, filePaths []string) string {
	lowerID := strings.ToLower(strings.TrimSpace(repoID))
	if mtpSidecarInPath(lowerID) {
		return "mtp-draft"
	}
	for _, p := range filePaths {
		base := strings.ToLower(filepath.Base(p))
		if strings.HasPrefix(base, "mtp-") {
			return "mtp-draft"
		}
	}
	for _, t := range tags {
		lt := strings.ToLower(strings.TrimSpace(t))
		if lt == "mtp-draft" || lt == "draft-mtp" || lt == "mtp-sidecar" {
			return "mtp-draft"
		}
	}
	if hasFusedMTPHint(lowerID, tags, filePaths) {
		return "mtp"
	}
	return ""
}

func mtpSidecarInPath(lower string) bool {
	if strings.Contains(lower, "/mtp-") {
		return true
	}
	// Repo name itself is an mtp- sidecar package: author/mtp-....
	if _, name, ok := strings.Cut(lower, "/"); ok && strings.HasPrefix(name, "mtp-") {
		return true
	}
	if !strings.Contains(lower, "/") && strings.HasPrefix(lower, "mtp-") {
		return true
	}
	return false
}

func hasFusedMTPHint(lowerID string, tags []string, filePaths []string) bool {
	if containsMTPToken(lowerID) {
		return true
	}
	for _, t := range tags {
		lt := strings.ToLower(strings.TrimSpace(t))
		if lt == "mtp" || lt == "multi-token-prediction" || lt == "multi_token_prediction" {
			return true
		}
	}
	for _, p := range filePaths {
		base := strings.ToLower(filepath.Base(p))
		if strings.HasPrefix(base, "mtp-") {
			continue // sidecar file, not fused trunk hint alone
		}
		if containsMTPToken(base) {
			return true
		}
	}
	return false
}

// containsMTPToken reports whether s has MTP as a delimited token
// (e.g. -MTP-, _MTP_, -mtp.gguf) rather than an accidental substring.
func containsMTPToken(s string) bool {
	s = strings.ToLower(s)
	for i := 0; i+3 <= len(s); i++ {
		if s[i:i+3] != "mtp" {
			continue
		}
		leftOK := i == 0 || !isASCIIAlnum(s[i-1])
		rightOK := i+3 == len(s) || !isASCIIAlnum(s[i+3])
		if leftOK && rightOK {
			return true
		}
	}
	return false
}

// ModalityLabel returns a short UI label for a modalities slice.
func ModalityLabel(mods []string) string {
	hasA, hasV := false, false
	for _, m := range mods {
		switch m {
		case "audio":
			hasA = true
		case "vision":
			hasV = true
		}
	}
	switch {
	case hasA && hasV:
		return "audio+vision"
	case hasA:
		return "audio"
	case hasV:
		return "vision"
	default:
		return ""
	}
}

// DetectLooped identifies looped / recurrent-depth transformer repositories
// (such as Inkling 2 Mini / inkling2_loop or ByteDance Ouro LoopLMs) so
// Discover can badge them and warn about minimum llama.cpp builds.
func DetectLooped(repoID string, tags []string, filePaths []string) string {
	lowerID := strings.ToLower(repoID)
	for _, t := range tags {
		lt := strings.ToLower(strings.TrimSpace(t))
		if lt == "inkling2_loop" || lt == "inkling2-loop" {
			return "inkling2_loop"
		}
		if lt == "ouro" || lt == "looplm" || lt == "looped-transformer" {
			return "ouro"
		}
	}
	if strings.Contains(lowerID, "inkling-2") || strings.Contains(lowerID, "inkling2") {
		return "inkling2_loop"
	}
	if containsToken(lowerID, "ouro") && (strings.Contains(lowerID, "1.4b") || strings.Contains(lowerID, "2.6b") ||
		strings.Contains(lowerID, "thinking") || strings.Contains(lowerID, "loop")) {
		return "ouro"
	}
	if containsToken(lowerID, "looplm") || strings.Contains(lowerID, "ringloop") {
		return "looped"
	}
	for _, p := range filePaths {
		base := strings.ToLower(filepath.Base(p))
		if strings.Contains(base, "inkling-2") || strings.Contains(base, "inkling2") {
			return "inkling2_loop"
		}
	}
	return ""
}
