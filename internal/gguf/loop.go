package gguf

import "strings"

// LoopInfo describes a looped / recurrent-depth transformer architecture
// (such as Thinking Machines' inkling2_loop or ByteDance's Ouro).
// Weights remain PhysicalLayers in size, while each recurrent pass through
// [CoreStart, CoreEnd) allocates distinct KV cache slots — giving
// EffectiveLayers total layer visits per token.
type LoopInfo struct {
	IsLooped        bool   `json:"is_looped"`
	CoreStart       uint32 `json:"core_start"`                  // inclusive physical layer index
	CoreEnd         uint32 `json:"core_end"`                    // exclusive physical layer index
	LoopCount       uint32 `json:"loop_count"`                  // passes through the loop core per token
	PhysicalLayers  uint32 `json:"physical_layers"`             // block_count
	EffectiveLayers uint32 `json:"effective_layers"`            // physical + (coreEnd-coreStart)*(loopCount-1)
	GateRank        uint32 `json:"gate_rank,omitempty"`         // loop.gate_rank when present
	Varying         bool   `json:"varying,omitempty"`           // loop.varying when present
	MinRuntimeBuild int    `json:"min_runtime_build,omitempty"` // minimum official llama.cpp build (e.g. 12600)
}

// MinRuntimeBuildForLoopedArch returns the minimum official llama.cpp build
// number known to support a looped architecture, or 0 if unconstrained.
func MinRuntimeBuildForLoopedArch(arch string) int {
	a := strings.ToLower(strings.TrimSpace(arch))
	switch {
	case a == "inkling2_loop" || a == "inkling2-loop" || strings.HasPrefix(a, "inkling2_loop"):
		return 12600
	case a == "ouro" || strings.HasPrefix(a, "ouro_"):
		return 12600
	default:
		return 0
	}
}

// IsLoopedArch reports whether general.architecture names a known looped LM.
func IsLoopedArch(arch string) bool {
	a := strings.ToLower(strings.TrimSpace(arch))
	return a == "inkling2_loop" || a == "inkling2-loop" || a == "ouro" || strings.HasSuffix(a, "_loop") || strings.HasSuffix(a, "-loop")
}

// DetectLoop extracts looped-layer metadata from GGUF KV entries.
// Returns nil for ordinary sequential models.
func DetectLoop(arch string, blockCount uint32, raw map[string]any) *LoopInfo {
	if raw == nil && !IsLoopedArch(arch) {
		return nil
	}
	getU32 := func(keys ...string) (uint32, bool) {
		for _, k := range keys {
			if v, ok := raw[k]; ok {
				if n, ok := toUint32(v); ok {
					return n, true
				}
			}
		}
		return 0, false
	}

	prefix := strings.TrimSpace(arch)
	withArch := func(suffix string) []string {
		if prefix != "" {
			return []string{prefix + "." + suffix, suffix}
		}
		return []string{suffix}
	}

	var coreStart, coreEnd, loopCount, gateRank uint32
	var hasStart, hasEnd, hasCount bool
	var varying bool

	if n, ok := getU32(withArch("loop.count")...); ok {
		loopCount, hasCount = n, true
	} else if n, ok := getU32(withArch("total_ut_steps")...); ok {
		// Ouro / universal-transformer style: whole stack loops N times.
		loopCount, hasCount = n, true
		coreStart, hasStart = 0, true
		coreEnd, hasEnd = blockCount, blockCount > 0
	} else if n, ok := getU32(withArch("n_loops")...); ok {
		loopCount, hasCount = n, true
	} else if n, ok := getU32(withArch("loop_count")...); ok {
		loopCount, hasCount = n, true
	}

	if n, ok := getU32(withArch("loop.start")...); ok {
		coreStart, hasStart = n, true
	}
	if n, ok := getU32(withArch("loop.end")...); ok {
		coreEnd, hasEnd = n, true
	}
	if n, ok := getU32(withArch("loop.gate_rank")...); ok {
		gateRank = n
	}
	for _, k := range withArch("loop.varying") {
		if rawBoolTrue(raw, k) {
			varying = true
			break
		}
	}

	// Only report looped if loopCount > 1 (or explicitly a looped architecture
	// with valid core bounds).
	if !hasCount || loopCount <= 1 {
		if !IsLoopedArch(arch) {
			return nil
		}
		// Known looped architecture without explicit count metadata: fall back
		// conservatively so UI still flags runtime compatibility.
		if strings.ToLower(strings.TrimSpace(arch)) == "ouro" {
			loopCount = 4
		} else {
			loopCount = 3
		}
	}

	if !hasStart {
		coreStart = 0
	}
	if !hasEnd || coreEnd == 0 {
		coreEnd = blockCount
	}
	if blockCount > 0 {
		if coreEnd > blockCount {
			coreEnd = blockCount
		}
		if coreStart > coreEnd {
			coreStart = 0
		}
	}

	coreSpan := uint32(0)
	if coreEnd > coreStart {
		coreSpan = coreEnd - coreStart
	}
	effective := blockCount
	if coreSpan > 0 && loopCount > 1 {
		effective = blockCount + coreSpan*(loopCount-1)
	}

	return &LoopInfo{
		IsLooped:        true,
		CoreStart:       coreStart,
		CoreEnd:         coreEnd,
		LoopCount:       loopCount,
		PhysicalLayers:  blockCount,
		EffectiveLayers: effective,
		GateRank:        gateRank,
		Varying:         varying,
		MinRuntimeBuild: MinRuntimeBuildForLoopedArch(arch),
	}
}
