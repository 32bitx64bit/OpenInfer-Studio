package profile

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"quantlab/core"
)

func TestStripExpertSegment(t *testing.T) {
	cases := []struct {
		in   string
		base string
		idx  int
		ok   bool
	}{
		{"blk.0.experts.17.ffn_up", "blk.0.ffn_up", 17, true},
		{"blk.0.expert.3.ffn_down.weight", "blk.0.ffn_down.weight", 3, true},
		{"blk.0.mlp.experts.2.gate_proj", "blk.0.mlp.gate_proj", 2, true},
		{"blk.0.ffn_up", "", 0, false},
		{"blk.0.experts.ffn_up", "", 0, false},
	}
	for _, c := range cases {
		base, idx, ok := stripExpertSegment(c.in)
		if base != c.base || idx != c.idx || ok != c.ok {
			t.Errorf("stripExpertSegment(%q) = (%q, %d, %v), want (%q, %d, %v)",
				c.in, base, idx, ok, c.base, c.idx, c.ok)
		}
	}
}

func TestJoinExpertImatrix(t *testing.T) {
	bank := &core.TensorBank{SourcePath: "/x", ModelID: "m", Tensors: []core.TensorDesc{
		{Name: "blk.0.ffn_up_exps.weight", DType: core.DTypeF32,
			Shape: []uint64{4, 4, 4}, Elements: 4 * 4 * 4, Length: 4 * 4 * 4 * 4},
	}}
	// Expert 1 is absent. The fused vector must retain every expert slot and
	// fill that slot from all three normalized, utilization-weighted experts.
	imatrix := map[string]ImatrixStats{
		"blk.0.experts.0.ffn_up": {
			Mean: 1, Samples: 100, Values: []float32{1, 1, 1, 1},
		},
		"blk.0.experts.2.ffn_up": {
			Mean: 10, Samples: 1000, Values: []float32{10, 10, 10, 10},
		},
		"blk.0.experts.3.ffn_up": {
			Mean: 5, Samples: 1000, Values: []float32{2, 4, 6, 8},
		},
	}
	joined := JoinExpertImatrix(imatrix, bank)
	if _, dup := joined["blk.0.experts.0.ffn_up"]; !dup {
		t.Fatal("original entries must survive")
	}
	st, ok := joined["blk.0.ffn_up_exps.weight"]
	if !ok {
		t.Fatalf("no synthesized fused entry: %v", joined)
	}
	if len(st.Values) != 16 {
		t.Fatalf("joined values len %d, want 16", len(st.Values))
	}
	cold := float32(math.Pow(0.1, 0.5))
	if abs(st.Values[0]-cold) > 0.0001 {
		t.Errorf("cold expert weight %v, want %v", st.Values[0], cold)
	}
	for c, want := range []float32{0.4, 0.8, 1.2, 1.6} {
		if abs(st.Values[12+c]-want) > 0.0001 {
			t.Errorf("expert 3 channel %d = %v, want %v", c, st.Values[12+c], want)
		}
		missingWant := (cold + 1 + want) / 3
		if abs(st.Values[4+c]-missingWant) > 0.0001 {
			t.Errorf("missing expert channel %d = %v, want %v", c, st.Values[4+c], missingWant)
		}
	}
	if abs(st.Values[8]-1) > 0.0001 {
		t.Errorf("hot expert weight %v, want 1", st.Values[8])
	}
	if st.Samples != 2100 {
		t.Errorf("samples %d, want 2100", st.Samples)
	}
	est := NewFallbackEstimator(joined)
	if !est.HasImportance("blk.0.ffn_up_exps.weight") {
		t.Error("estimator does not see the fused entry")
	}
}

func TestJoinExpertImatrixWarnsOnMissing(t *testing.T) {
	bank := &core.TensorBank{Tensors: []core.TensorDesc{{
		Name: "blk.0.ffn_up_exps.weight", Shape: []uint64{4, 4, 2},
	}}}
	imatrix := map[string]ImatrixStats{
		"blk.0.experts.0.ffn_up": {Mean: 1, Samples: 1, Values: []float32{1, 1, 1, 1}},
	}
	var warnings []string
	JoinExpertImatrix(imatrix, bank, func(format string, args ...any) {
		warnings = append(warnings, fmt.Sprintf(format, args...))
	})
	if len(warnings) == 0 || !strings.Contains(warnings[len(warnings)-1], "missing experts [1]") {
		t.Fatalf("missing-expert warning = %v", warnings)
	}
}

func TestJoinExpertImatrixDirectHitWins(t *testing.T) {
	bank := &core.TensorBank{SourcePath: "/x", ModelID: "m", Tensors: []core.TensorDesc{
		{Name: "blk.0.ffn_up_exps.weight", DType: core.DTypeF32,
			Shape: []uint64{4, 4, 4}, Elements: 4 * 4 * 4, Length: 4 * 4 * 4 * 4},
	}}
	values := make([]float32, 16)
	for i := range values {
		values[i] = 3
	}
	direct := ImatrixStats{Mean: 3, Samples: 42, Values: values}
	imatrix := map[string]ImatrixStats{
		"blk.0.ffn_up_exps":      direct,
		"blk.0.experts.0.ffn_up": {Mean: 10, Samples: 1000, Values: []float32{10, 10, 10, 10}},
	}
	got := JoinExpertImatrix(imatrix, bank)
	if got["blk.0.ffn_up_exps"].Samples != 42 {
		t.Errorf("direct hit must survive; samples %d, want 42", got["blk.0.ffn_up_exps"].Samples)
	}
	if _, synthesized := got["blk.0.ffn_up_exps.weight"]; synthesized {
		t.Error("synthesis must not overwrite the direct hit (.weight alternate resolves it)")
	}
	// The estimator resolves the direct hit through its .weight alternate.
	est := NewFallbackEstimator(got)
	if !est.HasImportance("blk.0.ffn_up_exps.weight") {
		t.Error("estimator must resolve the direct hit via alternate name")
	}
}

func TestJoinExpertImatrixRejectsMalformedDirectVector(t *testing.T) {
	bank := &core.TensorBank{Tensors: []core.TensorDesc{{
		Name: "blk.0.ffn_up_exps.weight", Shape: []uint64{4, 4, 2},
	}}}
	imatrix := map[string]ImatrixStats{
		"blk.0.ffn_up_exps.weight": {Mean: 3, Values: []float32{3}},
		"blk.0.experts.0.ffn_up":   {Mean: 1, Samples: 1, Values: []float32{1, 1, 1, 1}},
		"blk.0.experts.1.ffn_up":   {Mean: 2, Samples: 1, Values: []float32{2, 2, 2, 2}},
	}
	got := JoinExpertImatrix(imatrix, bank)
	st := got["blk.0.ffn_up_exps.weight"]
	if st.Samples != 2 || len(st.Values) != 8 {
		t.Fatalf("malformed direct entry was not replaced by complete join: %+v", st)
	}
}

func TestJoinExpertImatrixRejectsDirectOnlyMalformedVector(t *testing.T) {
	bank := &core.TensorBank{Tensors: []core.TensorDesc{{
		Name: "blk.0.ffn_up_exps.weight", Shape: []uint64{4, 4, 2},
	}}}
	got := JoinExpertImatrix(map[string]ImatrixStats{
		"blk.0.ffn_up_exps.weight": {Mean: 3, Values: []float32{3}},
	}, bank)
	if _, ok := lookupImatrixDefault(got, "blk.0.ffn_up_exps.weight"); ok {
		t.Fatal("malformed direct-only vector survived validation")
	}
}

func abs(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}
