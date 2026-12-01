package profile

import (
	"log"
	"math"
	"sort"
	"strconv"
	"strings"

	"quantlab/core"
)

// ExpertUtilAlpha scales per-expert importance by utilization^alpha when
// joining per-expert imatrix entries into one fused expert-stack entry.
// Utilization comes from per-expert activation-sample counts; alpha < 1
// keeps rare experts in play while letting heavily routed experts dominate
// within-tensor importance weighting, per router-traffic evidence.
const ExpertUtilAlpha = 0.5

// JoinExpertImatrix synthesizes imatrix entries for fused MoE expert-stack
// tensors (e.g. blk.N.ffn_up_exps.weight) from per-expert entries
// (e.g. blk.N.experts.J.ffn_up) when the file has no direct row for the
// fused name. Per-expert values are normalized to unit mean so a heavily
// activated expert does not dominate by absolute scale, then weighted by
// utilization^ExpertUtilAlpha and concatenated in expert order; the bank's
// fused tensor's row order is per-expert row blocks, matching llama.cpp's
// expert-stack layout. Direct hits (including .weight alternates) win
// over synthesized entries. The input map is not mutated.
func JoinExpertImatrix(imatrix map[string]ImatrixStats, bank *core.TensorBank, warnings ...func(string, ...any)) map[string]ImatrixStats {
	if bank == nil || len(imatrix) == 0 {
		return imatrix
	}
	warnf := func(format string, args ...any) { log.Printf("profile: "+format, args...) }
	if len(warnings) > 0 && warnings[0] != nil {
		warnf = warnings[0]
	}
	out := make(map[string]ImatrixStats, len(imatrix)+4)
	for k, v := range imatrix {
		out[k] = v
	}
	// Index normalized bases of per-expert entries.
	type expEntry struct {
		name string
		st   ImatrixStats
		idx  int
	}
	byBase := map[string][]expEntry{}
	for name, st := range imatrix {
		base, idx, ok := stripExpertSegment(name)
		if !ok {
			continue
		}
		byBase[base] = append(byBase[base], expEntry{name: name, st: st, idx: idx})
	}

tensors:
	for _, t := range bank.Tensors {
		if !isFusedExpertStack(t.Name) || len(t.Shape) != 3 {
			continue
		}
		width, n := t.Shape[0], t.Shape[2]
		if width == 0 || n == 0 || width > maxImatrixFloats || n > uint64(maxImatrixFloats)/width {
			warnf("fused imatrix %s: shape %v exceeds supported vector bounds", t.Name, t.Shape)
			continue
		}
		validVector := func(st ImatrixStats) bool {
			if len(st.Values) == 0 {
				return true // aggregate-only direct entries remain useful
			}
			if uint64(len(st.Values)) != width*n {
				return false
			}
			for _, v := range st.Values {
				if v < 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return false
				}
			}
			return true
		}
		for {
			st, ok := lookupImatrixDefault(out, t.Name)
			if !ok {
				break
			}
			if validVector(st) {
				continue tensors // a valid direct hit wins
			}
			name := t.Name
			if _, ok := out[name]; !ok {
				name = strings.TrimSuffix(t.Name, ".weight")
				if _, ok := out[name]; !ok {
					name = t.Name + ".weight"
				}
			}
			delete(out, name)
			warnf("fused imatrix %s: rejected direct vector with %d values, want %d finite nonnegative values", name, len(st.Values), width*n)
		}

		entries := byBase[fusedBase(t.Name)]
		sort.Slice(entries, func(i, j int) bool {
			if entries[i].idx != entries[j].idx {
				return entries[i].idx < entries[j].idx
			}
			if entries[i].st.Samples != entries[j].st.Samples {
				return entries[i].st.Samples < entries[j].st.Samples
			}
			return entries[i].name < entries[j].name
		})
		type observed struct {
			idx     int
			values  []float32
			samples uint64
		}
		seen := make(map[int]bool, len(entries))
		observedEntries := make([]observed, 0, len(entries))
		for _, e := range entries {
			if e.idx < 0 || uint64(e.idx) >= n {
				warnf("fused imatrix %s: rejected expert index %d outside [0,%d)", t.Name, e.idx, n)
				continue
			}
			if seen[e.idx] {
				warnf("fused imatrix %s: rejected duplicate expert index %d", t.Name, e.idx)
				continue
			}
			if uint64(len(e.st.Values)) != width {
				warnf("fused imatrix %s: rejected expert %d vector with %d values, want %d", t.Name, e.idx, len(e.st.Values), width)
				continue
			}
			var sum float64
			valid := true
			for _, v := range e.st.Values {
				x := float64(v)
				if x < 0 || math.IsNaN(x) || math.IsInf(x, 0) {
					valid = false
					break
				}
				sum += x
			}
			mean := sum / float64(width)
			if !valid || !(mean > 0) || math.IsInf(mean, 0) {
				warnf("fused imatrix %s: rejected expert %d with a non-finite or zero-mean vector", t.Name, e.idx)
				continue
			}
			vals := make([]float32, width)
			for i, v := range e.st.Values {
				vals[i] = float32(float64(v) / mean)
			}
			seen[e.idx] = true
			observedEntries = append(observedEntries, observed{idx: e.idx, values: vals, samples: e.st.Samples})
		}
		if len(observedEntries) == 0 {
			warnf("fused imatrix %s: no usable expert vectors; using uniform importance", t.Name)
			continue
		}
		var maxSamples, totalSamples uint64
		for _, e := range observedEntries {
			if e.samples > maxSamples {
				maxSamples = e.samples
			}
			totalSamples += e.samples
		}
		joined := make([]float32, int(width*n))
		mean := make([]float64, width)
		filled := make([]bool, n)
		for _, e := range observedEntries {
			util := 1.0
			if maxSamples > 0 {
				util = math.Pow(float64(e.samples)/float64(maxSamples), ExpertUtilAlpha)
			}
			for c, v := range e.values {
				x := float64(v) * util
				joined[e.idx*int(width)+c] = float32(x)
				mean[c] += x
			}
			filled[e.idx] = true
		}
		for c := range mean {
			mean[c] /= float64(len(observedEntries))
		}
		var missing []int
		for i := 0; i < int(n); i++ {
			if filled[i] {
				continue
			}
			missing = append(missing, i)
			for c, v := range mean {
				joined[i*int(width)+c] = float32(v)
			}
		}
		if len(missing) > 0 {
			warnf("fused imatrix %s: filled missing experts %v with the observed channel-wise mean", t.Name, missing)
		}
		st := aggregateImatrix(joined, nil, len(joined) <= maxImatrixVector)
		st.Samples = totalSamples
		out[t.Name] = st
	}
	return out
}

// isFusedExpertStack reports whether name looks like a fused expert stack.
func isFusedExpertStack(name string) bool {
	n := strings.ToLower(strings.TrimSuffix(name, ".weight"))
	return strings.Contains(n, "_exps")
}

// fusedBase strips the _exps decoration for per-expert entry matching:
// "blk.3.ffn_up_exps.weight" -> "blk.3.ffn_up".
func fusedBase(name string) string {
	n := strings.TrimSuffix(name, ".weight")
	n = strings.TrimSuffix(n, "_exps")
	return n
}

// stripExpertSegment removes an "experts.J" / "expert.J" segment from an
// imatrix entry name, returning the base and expert index:
// "blk.0.experts.17.ffn_up" -> ("blk.0.ffn_up", 17, true).
func stripExpertSegment(name string) (string, int, bool) {
	segs := strings.Split(name, ".")
	var out []string
	idx := -1
	found := false
	for i := 0; i < len(segs); i++ {
		s := segs[i]
		if (s == "experts" || s == "expert") && i+1 < len(segs) {
			if n, err := strconv.Atoi(segs[i+1]); err == nil {
				if !found {
					idx = n
					found = true
				}
				i++
				continue
			}
		}
		out = append(out, s)
	}
	if !found {
		return "", 0, false
	}
	return strings.Join(out, "."), idx, true
}

// lookupImatrixDefault mirrors the name-alternation used by
// FallbackEstimator.stats without the estimator.
func lookupImatrixDefault(m map[string]ImatrixStats, name string) (ImatrixStats, bool) {
	if st, ok := m[name]; ok {
		return st, true
	}
	alt := name
	if strings.HasSuffix(name, ".weight") {
		alt = strings.TrimSuffix(name, ".weight")
	} else {
		alt = name + ".weight"
	}
	if st, ok := m[alt]; ok {
		return st, true
	}
	return ImatrixStats{}, false
}
