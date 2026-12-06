package gguf

import (
	"strings"
)

// EngramInfo describes an architecture's Engram / Per-Layer Embedding (PLE)
// lookup table (e.g. Qwen 4's per_layer_token_embd.weight, Gemma 3n/4 PLE, or
// DeepSeek Engram tables). Unlike dense transformer weights, these multi-GB
// tables are queried sparsely per token and can be hot-loaded from SSD via
// mmap (--lazy-mode on), kept resident in system RAM (--lazy-mode off +
// --override-tensor ...=CPU), or placed on GPU VRAM.
type EngramInfo struct {
	HasEngram  bool   `json:"has_engram"`
	TensorName string `json:"tensor_name,omitempty"` // primary matched tensor name, e.g. "per_layer_token_embd.weight"
	Pattern    string `json:"pattern,omitempty"`     // regex stem for --override-tensor, e.g. "per_layer_token_embd"
	Bytes      uint64 `json:"bytes,omitempty"`       // exact tensor byte size across shards
	Parameters uint64 `json:"parameters,omitempty"`  // exact element count across shards
	Quant      string `json:"quant,omitempty"`       // ggml type name, e.g. "q8_0", "iq4_nl", "bf16"
}

// DefaultEngramTensorPattern is the mainline llama.cpp tensor name stem for
// LLM_TENSOR_PER_LAYER_TOKEN_EMBD when exact tensor inspection is unavailable.
const DefaultEngramTensorPattern = "per_layer_token_embd"

// IsEngramArch reports whether general.architecture names a model family known
// to ship an Engram / Per-Layer N-gram Embedding table.
func IsEngramArch(arch string) bool {
	a := strings.ToLower(strings.TrimSpace(arch))
	switch {
	case a == "qwen4" || a == "qwen4moe" || a == "qwen4_moe" || a == "qwen4_exp" || a == "qwen4exp":
		return true
	case strings.HasPrefix(a, "qwen4_") || strings.HasPrefix(a, "qwen4-"):
		return true
	case a == "qwen38" || a == "qwen38moe" || a == "qwen38_moe":
		return true
	case strings.HasPrefix(a, "deepseek41") || strings.Contains(a, "engram"):
		return true
	default:
		return false
	}
}

// matchEngramTensor reports whether a GGUF tensor name is a large Engram / PLE
// lookup table tensor (excluding small gates/projections like engram_gate or
// per_layer_model_proj) and returns the clean --override-tensor pattern stem.
func matchEngramTensor(name string) (pattern string, ok bool) {
	lower := strings.ToLower(strings.TrimSpace(name))
	if lower == "" {
		return "", false
	}
	// Reject small routing/projection/norm weights that share a prefix.
	for _, skip := range []string{"_gate", "_proj", "_norm", "_scale", "_bias", "_router", "_kv_"} {
		if strings.Contains(lower, skip) {
			return "", false
		}
	}
	switch {
	case strings.Contains(lower, "per_layer_token_embd"):
		return "per_layer_token_embd", true
	case strings.Contains(lower, "ple_ngram_embd"):
		return "ple_ngram_embd", true
	case strings.Contains(lower, "engram_embd"):
		return "engram_embd", true
	case strings.Contains(lower, "engram_table"):
		return "engram_table", true
	case strings.Contains(lower, "ngram_embd"):
		return "ngram_embd", true
	default:
		return "", false
	}
}

// DetectEngramFromTensors inspects a GGUF tensor table for Engram / PLE lookup
// tensors, summing their exact on-disk size and element count.
func DetectEngramFromTensors(tensors []Tensor) *EngramInfo {
	var info *EngramInfo
	var largest uint64
	for _, t := range tensors {
		pat, ok := matchEngramTensor(t.Name)
		if !ok {
			continue
		}
		if info == nil {
			info = &EngramInfo{
				HasEngram:  true,
				TensorName: t.Name,
				Pattern:    pat,
				Quant:      strings.ToUpper(t.TypeName),
			}
			largest = t.Bytes
		} else if t.Bytes > largest {
			info.TensorName = t.Name
			info.Pattern = pat
			if t.TypeName != "" {
				info.Quant = strings.ToUpper(t.TypeName)
			}
			largest = t.Bytes
		}
		info.Bytes += t.Bytes
		info.Parameters += t.Elements
	}
	return info
}

// DetectEngramMetadata checks GGUF KV metadata and architecture name for
// Engram / Per-Layer Embedding declarations. Returns nil when no signal exists.
func DetectEngramMetadata(arch string, raw map[string]any) *EngramInfo {
	if raw == nil && !IsEngramArch(arch) {
		return nil
	}
	hasKV := false
	for k, v := range raw {
		lk := strings.ToLower(k)
		switch {
		case strings.HasSuffix(lk, ".embedding_length_per_layer"),
			strings.HasSuffix(lk, ".per_layer_embedding_length"),
			strings.HasSuffix(lk, ".vocab_size_per_layer"),
			strings.HasSuffix(lk, ".ple_n_heads"),
			strings.HasSuffix(lk, ".ple.vocab_size"),
			strings.HasSuffix(lk, ".ple.embedding_length"),
			strings.Contains(lk, ".engram."),
			strings.Contains(lk, ".engram_"):
			if n, ok := toUint64(v); ok && n > 0 {
				hasKV = true
			} else if rawBoolTrue(raw, k) {
				hasKV = true
			}
		}
		if hasKV {
			break
		}
	}
	if !hasKV && !IsEngramArch(arch) {
		return nil
	}
	return &EngramInfo{
		HasEngram: true,
		Pattern:   DefaultEngramTensorPattern,
	}
}

// DetectEngramFiles inspects the tensor tables across all GGUF shard paths
// (reading headers only — no weight payloads) to find Engram / PLE tables and
// compute their exact byte size. Falls back to metadata/architecture detection
// when tensors are unavailable.
func DetectEngramFiles(paths []string, md *Metadata) *EngramInfo {
	var all []Tensor
	for _, p := range paths {
		if strings.TrimSpace(p) == "" {
			continue
		}
		ts, _, err := ListTensors(p)
		if err != nil || len(ts) == 0 {
			continue
		}
		all = append(all, ts...)
	}
	if info := DetectEngramFromTensors(all); info != nil {
		return info
	}
	if md != nil {
		if md.Engram != nil && md.Engram.HasEngram {
			cp := *md.Engram
			if cp.Pattern == "" {
				cp.Pattern = DefaultEngramTensorPattern
			}
			return &cp
		}
		return DetectEngramMetadata(md.Architecture, md.Raw)
	}
	return nil
}

// EstimatedEngramBytes returns the Engram table's exact byte size when known,
// or a conservative heuristic share (~35% of total model weight bytes, typical
// for Qwen 4 class models) when detected from metadata/architecture alone.
func EstimatedEngramBytes(info *EngramInfo, totalWeightBytes int64) int64 {
	if info == nil || !info.HasEngram {
		return 0
	}
	if info.Bytes > 0 {
		b := int64(info.Bytes)
		if totalWeightBytes > 0 && b > totalWeightBytes {
			return totalWeightBytes
		}
		return b
	}
	if totalWeightBytes <= 0 {
		return 0
	}
	return totalWeightBytes * 35 / 100
}
