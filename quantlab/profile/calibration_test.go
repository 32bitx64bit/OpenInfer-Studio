package profile

import (
	"bytes"
	"math"
	"testing"
	"time"

	"quantlab/core"
	"quantlab/kld"
)

// cacheFrom builds a measured cache with synthetic per-weight losses for
// every (tensor, dtype) in pairs.
func cacheFrom(t *testing.T, modelID string, pairs map[string]map[core.DType]float64) *Cache {
	t.Helper()
	c := NewCache(modelID, "sha-test")
	prov := core.Provenance{Tool: "test", RunID: "r1", MeasuredAt: time.Unix(0, 0).UTC()}
	names := make([]string, 0, len(pairs))
	for n := range pairs {
		names = append(names, n)
	}
	for _, n := range names {
		for d, v := range pairs[n] {
			if err := c.Put(CandidateLoss{
				TensorName: n, Target: d, Loss: v,
				Evidence: EvidenceMeasured, Confidence: 0.75, Prov: &prov,
			}); err != nil {
				t.Fatal(err)
			}
		}
	}
	return c
}

func TestFitCalibrationTooFewSamples(t *testing.T) {
	bank := smallBank(2)
	c := cacheFrom(t, "m", map[string]map[core.DType]float64{
		"blk.0.attn_q.weight": {core.DTypeQ4_K_T: 0.01},
		"blk.1.attn_q.weight": {core.DTypeQ4_K_T: 0.02},
	})
	est := NewFallbackEstimator(nil)
	if cal := FitCalibration(bank, c, est, "test"); cal != nil {
		t.Fatalf("expected nil calibration for 2 samples, got %+v", cal)
	}
}

func TestFitCalibrationCorrection(t *testing.T) {
	bank := smallBank(8)
	est := NewFallbackEstimator(nil)
	est.BindBank(bank)
	// Synthetic ground truth: measured per-weight loss = heuristic * 3 for
	// every tensor/dtype (a constant multiplicative offset).
	pairs := map[string]map[core.DType]float64{}
	for _, td := range bank.Tensors {
		m := map[core.DType]float64{}
		for _, d := range []core.DType{core.DTypeQ4_K_T, core.DTypeQ8_0, core.DTypeQ2_K} {
			h, _ := est.heuristic(td, d)
			m[d] = h / float64(td.Elements) * 3
		}
		pairs[td.Name] = m
	}
	c := cacheFrom(t, "m", pairs)
	cal := FitCalibration(bank, c, est, "test")
	if cal == nil {
		t.Fatal("expected fitted calibration")
	}
	if cal.Samples != 8*3 {
		t.Errorf("samples %d, want 24", cal.Samples)
	}
	if cal.R2 < 0.75 {
		// A constant multiplicative offset in log space is mostly, but not
		// entirely, explained by the feature set; the intercept catches the
		// rest. The measured severity table (Phase 4) widened the heuristic
		// range across dtypes (Q8_0/Q2_K ratio 291× → 1610×), so the ridge
		// fit on standardized features is less exact; R2 stays high but
		// need not be ~1.
		t.Errorf("R2 %.4f, want >0.75 for a constant offset", cal.R2)
	}
	est2 := NewFallbackEstimator(nil)
	est2.BindBank(bank)
	est2.SetCalibration(cal)
	td := bank.Tensors[0]
	hBefore, _ := est.heuristic(td, core.DTypeQ4_K_T)
	after, _ := est2.Estimate(td, core.DTypeQ4_K_T)
	ratio := after / hBefore
	if math.Abs(ratio-3) > 0.5 {
		t.Errorf("correction ratio %.3f, want ~3", ratio)
	}
}

func TestSearchOnlyHistoryDoesNotTrainCalibration(t *testing.T) {
	bank := smallBank(calMinSamples)
	cache := NewCache("m", "sha-test")
	group := core.MoveGroup{ID: "search"}
	elements := make(map[string]uint64, len(bank.Tensors))
	for _, td := range bank.Tensors {
		group.Moves = append(group.Moves, core.Move{TensorName: td.Name, From: core.DTypeQ2_K, To: core.DTypeQ4_K_T})
		elements[td.Name] = td.Elements
	}
	history := []kld.Step{
		{Kind: "baseline", KLD: 1},
		{Kind: "solo", Accepted: true, KLD: 0.25, GroupIDs: []string{group.ID}},
	}
	if n, err := IngestKLDHistory(cache, history, []core.MoveGroup{group}, elements, "search", time.Unix(0, 0).UTC()); err != nil || n != 0 {
		t.Fatalf("search ingest = %d, %v; want no absolute losses", n, err)
	}
	est := NewFallbackEstimator(nil)
	est.BindBank(bank)
	if cal := FitCalibration(bank, cache, est, "search-only"); cal != nil {
		t.Fatalf("relative search history trained calibration: %+v", cal)
	}
}

func doubleCalibration() *Calibration {
	cal := &Calibration{
		Features: 10, Beta: make([]float64, 10), Mean: make([]float64, 10), Std: make([]float64, 10),
		Intercept: math.Log10(2), MinCorr: calCorrMin, MaxCorr: calCorrMax,
	}
	cal.Beta[0] = 1 // PredictLog = log10(heuristic) + log10(2).
	for i := range cal.Std {
		cal.Std[i] = 1
	}
	return cal
}

func TestSolveAlignsExactAndCalibratedHeuristicUnits(t *testing.T) {
	bank := smallBank(2)
	cands := []core.DType{core.DTypeQ4_K_T}
	plain := NewFallbackEstimator(nil)
	plain.BindBank(bank)
	h0, _ := plain.heuristic(bank.Tensors[0], cands[0])
	h1, _ := plain.heuristic(bank.Tensors[1], cands[0])
	// The unaligned exact estimate is 0.1*h0. A calibrated overlap therefore
	// has ratio 20 and aligned exact loss 2*h0.
	sse := 0.1 * h0 / (exactUnitAlign * plain.role(bank.Tensors[0].Name) * depthFactor(bank.Tensors[0].Name))
	exact := map[string]map[core.DType]float64{bank.Tensors[0].Name: {cands[0]: sse}}
	res, err := Solve(Request{
		Bank: bank, Candidates: cands, ExactLoss: exact, Calibration: doubleCalibration(),
		ConfidencePenalty: math.SmallestNonzeroFloat64,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := 2 * (h0 + h1)
	if math.Abs(res.Diag.TotalLoss-want) > 1e-9*want {
		t.Fatalf("mixed exact/heuristic loss = %g, want calibrated aligned %g", res.Diag.TotalLoss, want)
	}
}

func TestSolveWithoutExactOverlapDisablesCalibration(t *testing.T) {
	bank := smallBank(2)
	cands := []core.DType{core.DTypeQ4_K_T}
	plain := NewFallbackEstimator(nil)
	plain.BindBank(bank)
	h0, _ := plain.heuristic(bank.Tensors[0], cands[0])
	h1, _ := plain.heuristic(bank.Tensors[1], cands[0])
	exact := map[string]map[core.DType]float64{bank.Tensors[0].Name: {core.DTypeQ2_K: 1}}
	res, err := Solve(Request{
		Bank: bank, Candidates: cands, ExactLoss: exact, Calibration: doubleCalibration(),
		ConfidencePenalty: math.SmallestNonzeroFloat64,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := h0 + h1
	if math.Abs(res.Diag.TotalLoss-want) > 1e-9*want {
		t.Fatalf("no-overlap loss = %g, want entirely uncalibrated %g", res.Diag.TotalLoss, want)
	}
}

func TestCalibrationClamp(t *testing.T) {
	cal := &Calibration{Features: 1, Beta: []float64{10}, Mean: []float64{0}, Std: []float64{1},
		Intercept: 0, MinCorr: calCorrMin, MaxCorr: calCorrMax}
	if got := cal.Correction([]float64{5}, 1); got != calCorrMax {
		t.Errorf("correction %v, want clamp max %v", got, calCorrMax)
	}
	if got := cal.Correction([]float64{-5}, 1); got != calCorrMin {
		t.Errorf("correction %v, want clamp min %v", got, calCorrMin)
	}
}

func TestCalibrationStoreRoundTrip(t *testing.T) {
	s := NewCalibrationStore("m", "sha", "llama")
	s.Levels[LevelModel] = &Calibration{Features: 2, Beta: []float64{0.1, -0.2},
		Mean: []float64{0, 0}, Std: []float64{1, 1}, Samples: 20, MinCorr: calCorrMin, MaxCorr: calCorrMax}
	s.Samples[LevelModel] = 20
	var buf bytes.Buffer
	if err := SaveCalibration(&buf, s); err != nil {
		t.Fatal(err)
	}
	raw := append([]byte(nil), buf.Bytes()...)
	got, err := LoadCalibration(&buf, "m", "sha")
	if err != nil {
		t.Fatal(err)
	}
	if got.Resolve("llama") == nil || got.Resolve("llama").Samples != 20 {
		t.Fatal("resolve failed")
	}
	buf2 := bytes.NewBuffer(raw)
	// identity mismatch yields nil silently
	other, err := LoadCalibration(buf2, "other", "sha2")
	if err != nil {
		t.Fatal(err)
	}
	if other != nil {
		t.Fatal("identity mismatch must yield nil")
	}
	old := bytes.Replace(raw, []byte(`"version": 2`), []byte(`"version": 1`), 1)
	if _, err := LoadCalibration(bytes.NewReader(old), "m", "sha"); err == nil {
		t.Fatal("pre-fix calibration store version accepted")
	}
}

func smallBank(n int) *core.TensorBank {
	b := &core.TensorBank{SourcePath: "/dev/null", ModelID: "m"}
	for i := 0; i < n; i++ {
		b.Tensors = append(b.Tensors, core.TensorDesc{
			Name:  "blk." + itoa(i) + ".attn_q.weight",
			DType: core.DTypeF32, Shape: []uint64{256, 64},
			Elements: 256 * 64, Length: 256 * 64 * 4,
		})
	}
	return b
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var d []byte
	for i > 0 {
		d = append([]byte{byte('0' + i%10)}, d...)
		i /= 10
	}
	return string(d)
}
