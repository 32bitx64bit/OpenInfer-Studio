package pipeline

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"quantlab/anchor"
	"quantlab/core"
	"quantlab/orchestrate"
	"quantlab/profile"
	"quantlab/qtype"
	"quantlab/state"
	"quantlab/tensorbank"
)

// finiteF16Payloads rewrites every F16 tensor payload of a fixture GGUF with
// small finite values so the exact loss table (which streams the source
// through the reference quantizers) produces usable rows; writeGGUF fills
// payloads with random bytes, most of which decode to NaN/Inf.
func finiteF16Payloads(t *testing.T, path string) {
	t.Helper()
	s, err := tensorbank.OpenSource(path)
	if err != nil {
		t.Fatal(err)
	}
	f, err := tensorbank.Parse(s)
	if err != nil {
		s.Close()
		t.Fatal(err)
	}
	type span struct {
		off int64
		n   uint64
	}
	var spans []span
	for _, ti := range f.Tensors {
		if ti.DType == core.DTypeF16 {
			spans = append(spans, span{f.PayloadOffset(ti), ti.Elements})
		}
	}
	s.Close()
	fh, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer fh.Close()
	rng := rand.New(rand.NewSource(11))
	for _, sp := range spans {
		buf := make([]byte, 2*sp.n)
		for i := uint64(0); i < sp.n; i++ {
			v := float32(rng.NormFloat64() * 0.05)
			binary.LittleEndian.PutUint16(buf[2*i:], qtype.F16Bits(v))
		}
		if _, err := fh.WriteAt(buf, sp.off); err != nil {
			t.Fatal(err)
		}
	}
}

// probeKLD is the fake harness's model of this fixture: attention is very
// sensitive to Q3_K, ffn_down barely, Q8_0 costs a small background.
func probeKLD(t *testing.T) func(path string) (float64, bool) {
	return func(path string) (float64, bool) {
		s, err := tensorbank.OpenSource(path)
		if err != nil {
			return 0, false
		}
		defer s.Close()
		f, err := tensorbank.Parse(s)
		if err != nil {
			return 0, false
		}
		kld := 0.001
		for _, ti := range f.Tensors {
			switch {
			case ti.DType == core.DTypeF16 || ti.DType == core.DTypeF32:
			case ti.DType == core.DTypeQ8_0:
				kld += 0.0005
			case strings.Contains(ti.Name, "attn_q"):
				kld += 0.4
			case strings.Contains(ti.Name, "ffn_down"):
				kld += 0.01
			}
		}
		return kld, true
	}
}

func TestSolveCalibratesSensitivityWithProbes(t *testing.T) {
	f := newFixture(t, 230000)
	finiteF16Payloads(t, f.src)
	f.runner.kldForModel = probeKLD(t)
	r := f.planEffort("sens", "profiled", nil)
	e := f.engine(r)
	e.StageLimit = 3 // assemble, anchor, solve
	if err := e.Resume(context.Background()); err != nil {
		t.Fatal(err)
	}
	store := state.Store{Dir: f.stateDir}
	done, err := store.Load("sens")
	if err != nil {
		t.Fatal(err)
	}
	if next, ok := done.NextStage(); !ok || next != core.StageQuantize {
		t.Fatalf("next stage = %v %v, want quantize", next, ok)
	}

	// The probe record: background plus one probe per role (norms excluded).
	var st sensitivityState
	data, err := os.ReadFile(filepath.Join(done.Config.WorkDir, "sensitivity.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	if st.Background == nil || *st.Background <= 0 {
		t.Fatalf("no background KLD: %+v", st)
	}
	if len(st.Probes) != 2 || st.Probes["attn_q"].ProbeDType != core.DTypeQ3_K || st.Probes["ffn_down"].ProbeDType != core.DTypeQ3_K {
		t.Fatalf("probes = %+v", st.Probes)
	}
	if st.Probes["attn_q"].KLD <= st.Probes["ffn_down"].KLD {
		t.Fatalf("attn_q probe %v should exceed ffn_down probe %v", st.Probes["attn_q"].KLD, st.Probes["ffn_down"].KLD)
	}
	// Two-rung fit: each role also has a second probe at a distinct rung.
	if len(st.Probes2) != 2 {
		t.Fatalf("second-rung probes = %+v", st.Probes2)
	}
	for role, p := range st.Probes2 {
		if p.ProbeDType == st.Probes[role].ProbeDType {
			t.Errorf("role %s second rung %s repeats the first", role, p.ProbeDType)
		}
	}
	// Background + 2 roles × 2 rungs = 5 KLD evaluations, plus one
	// baseline capture.
	if got := len(f.runner.evaluated); got != 5 {
		t.Fatalf("KLD evaluations = %d (%v), want 5", got, f.runner.evaluated)
	}
	for _, p := range f.runner.evaluated {
		if _, err := os.Stat(p); err == nil {
			t.Errorf("probe model %s left on disk", p)
		}
	}
	if _, err := os.Stat(filepath.Join(done.Config.WorkDir, "anchors", "probes")); !os.IsNotExist(err) {
		t.Errorf("probe scratch not removed: %v", err)
	}

	// The solve consumed the calibration and spent bytes on attention.
	var prof struct {
		Profile     *core.Profile        `json:"profile"`
		Sensitivity *profile.Sensitivity `json:"sensitivity"`
	}
	data, err = os.ReadFile(done.Artifacts[core.StageSolve])
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &prof); err != nil {
		t.Fatal(err)
	}
	if prof.Sensitivity == nil || len(prof.Sensitivity.Roles) != 2 {
		t.Fatalf("profile.json sensitivity = %+v", prof.Sensitivity)
	}
	target := map[string]core.DType{}
	for _, qa := range prof.Profile.Assignments {
		target[qa.TensorName] = qa.Target
	}
	if anchor.Rank(target["blk.0.attn_q.weight"]) >= anchor.Rank(target["blk.0.ffn_down.weight"]) {
		t.Errorf("attn_q %s should outrank ffn_down %s under a binding budget", target["blk.0.attn_q.weight"], target["blk.0.ffn_down.weight"])
	}
	if target["blk.0.attn_norm.weight"] != core.DTypeF32 {
		t.Errorf("norm = %s, want preserved", target["blk.0.attn_norm.weight"])
	}

	// Resume: re-executing solve must reuse the checkpointed probes and the
	// exact table without touching llama-perplexity again.
	done.Completed = done.Completed[:2]
	delete(done.Artifacts, core.StageSolve)
	if err := store.Save(done); err != nil {
		t.Fatal(err)
	}
	before := len(f.runner.evaluated)
	e2 := f.engine(done)
	e2.StageLimit = 1
	if err := e2.Resume(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got := len(f.runner.evaluated); got != before {
		t.Fatalf("resumed solve re-ran %d probe evaluations", got-before)
	}
}

func TestFastEffortSkipsSensitivityProbes(t *testing.T) {
	f := newFixture(t, 230000)
	finiteF16Payloads(t, f.src)
	f.runner.kldForModel = probeKLD(t)
	r := f.planEffort("nosens", "fast", nil)
	e := f.engine(r)
	e.StageLimit = 3
	if err := e.Resume(context.Background()); err != nil {
		t.Fatal(err)
	}
	if len(f.runner.evaluated) != 0 {
		t.Fatalf("fast solve ran %d KLD evaluations", len(f.runner.evaluated))
	}
	if _, err := os.Stat(filepath.Join(r.Config.WorkDir, "sensitivity.json")); !os.IsNotExist(err) {
		t.Fatal("fast effort wrote sensitivity.json")
	}
	// Explicit opt-out on profiled behaves the same.
	f2 := newFixture(t, 230000)
	finiteF16Payloads(t, f2.src)
	f2.runner.kldForModel = probeKLD(t)
	r2 := f2.planEffort("optout", "profiled", func(o *PlanOptions) { o.NoSensitivity = true })
	e2 := f2.engine(r2)
	e2.StageLimit = 3
	if err := e2.Resume(context.Background()); err != nil {
		t.Fatal(err)
	}
	if len(f2.runner.evaluated) != 0 {
		t.Fatalf("-no-sensitivity solve ran %d KLD evaluations", len(f2.runner.evaluated))
	}
}

func TestCalibratedRoleKLDFloorsNoise(t *testing.T) {
	// Below or at background: keep the conservative share, never zero/free.
	if got := calibratedRoleKLD(0.001, 0.004); got != minProbeMargin*0.004 {
		t.Errorf("below-background KLD = %v, want %v", got, minProbeMargin*0.004)
	}
	if got := calibratedRoleKLD(0.004, 0.004); got != minProbeMargin*0.004 {
		t.Errorf("at-background KLD = %v, want %v", got, minProbeMargin*0.004)
	}
	// Just under the margin floors too.
	if got := calibratedRoleKLD(0.004+0.49*0.004, 0.004); got != minProbeMargin*0.004 {
		t.Errorf("sub-margin KLD = %v, want floor", got)
	}
	// Above the margin the measurement is used as-is.
	if got := calibratedRoleKLD(0.010, 0.004); got != 0.006 {
		t.Errorf("measured-above-margin KLD = %v, want 0.006", got)
	}
}

// Probes must tune on the disjoint search holdout, not the final evaluation
// corpus. When a distinct search.txt exists next to evaluation.txt, probe
// evals use it; the final evaluation still scores evaluation.txt.
func TestProbesUseSearchCorpus(t *testing.T) {
	f := newFixture(t, 230000)
	finiteF16Payloads(t, f.src)
	f.runner.kldForModel = probeKLD(t)
	r := f.planEffort("corpus", "profiled", nil)

	// Materialize the tuning holdout after planning: searchCorpusPath
	// discovers search.txt next to EvalCorpus when Config.SearchCorpus is
	// empty (backward-compatible path).
	evalDir := filepath.Dir(r.Config.EvalCorpus)
	searchPath := filepath.Join(evalDir, "search.txt")
	if err := os.WriteFile(searchPath, []byte("search holdout text for probe tuning only\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	e := f.engine(r)
	e.StageLimit = 3 // assemble, anchor, solve
	if err := e.Resume(context.Background()); err != nil {
		t.Fatal(err)
	}

	// Every probe and baseline eval must use search.txt, never evaluation.txt.
	evalAbs, _ := filepath.Abs(r.Config.EvalCorpus)
	searchAbs, _ := filepath.Abs(searchPath)
	foundSearch := false
	for _, c := range f.runner.corpora {
		cAbs, _ := filepath.Abs(c)
		if cAbs == evalAbs {
			t.Errorf("probe/eval shared the final evaluation corpus %s", c)
		}
		if cAbs == searchAbs {
			foundSearch = true
		}
	}
	if !foundSearch {
		t.Errorf("no evaluation used the search corpus %s; corpora=%v", searchPath, f.runner.corpora)
	}
}

func TestPlanDepthProbesSplitsFamilies(t *testing.T) {
	probe := map[string]core.DType{
		"blk.0.attn_q.weight": core.DTypeQ3_K,
		"blk.0.ffn_up.weight": core.DTypeQ3_K,
		"blk.5.attn_q.weight": core.DTypeQ3_K,
		"blk.9.ffn_up.weight": core.DTypeQ4_0,
	}
	buckets := profile.DepthBuckets(10)
	split := planDepthProbes(buckets, probe, true)
	combined := planDepthProbes(buckets, probe, false)
	keys := func(ps []depthProbe) map[string]int {
		m := map[string]int{}
		for _, p := range ps {
			m[p.key] = len(p.dtypes)
		}
		return m
	}
	ks, kc := keys(split), keys(combined)
	want := map[string]int{"depth-mix-0-0": 1, "depth-ffn-0-0": 1, "depth-mix-5-6": 1, "depth-ffn-9-9": 1}
	if len(ks) != len(want) {
		t.Fatalf("split probes = %v, want %v", ks, want)
	}
	for k, n := range want {
		if ks[k] != n {
			t.Errorf("split probe %s = %d tensors, want %d (all %v)", k, ks[k], n, ks)
		}
	}
	if kc["depth-0-0"] != 2 || len(kc) != 3 {
		t.Errorf("combined probes = %v", kc)
	}
}

func newDepthFixture(t *testing.T) *fixture {
	t.Helper()
	f := newFixture(t, 230000)
	var tensors []gtensor
	for layer := 0; layer < 8; layer++ {
		tensors = append(tensors, gtensor{
			name: fmt.Sprintf("blk.%d.attn_q.weight", layer), dt: core.DTypeF16, shape: []uint64{256, 256},
		})
	}
	if err := writeGGUF(f.src, tensors); err != nil {
		t.Fatal(err)
	}
	finiteF16Payloads(t, f.src)
	return f
}

func runDepthFixture(t *testing.T, f *fixture, runID string, out *bytes.Buffer) error {
	t.Helper()
	r := f.planEffort(runID, "profiled", nil)
	e := f.engine(r)
	e.Extra.NoDepthSplit = true
	e.Extra.NoTwoRung = true
	e.StageLimit = 3
	if out != nil {
		e.Out = out
	}
	return e.Resume(context.Background())
}

func TestDepthProbesRetryLowSignalWithLongerCorpus(t *testing.T) {
	f := newDepthFixture(t)
	f.runner.kldForEval = func(path string, chunks int) (float64, bool) {
		if chunks == 2 {
			return 0.01, true // initial background and every initial bucket
		}
		if strings.Contains(path, "background-depth-retry") {
			return 0.02, true
		}
		return 0.12, true
	}
	if err := runDepthFixture(t, f, "depth-retry", nil); err != nil {
		t.Fatal(err)
	}
	store := state.Store{Dir: f.stateDir}
	done, err := store.Load("depth-retry")
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(done.Config.WorkDir, "sensitivity.json"))
	if err != nil {
		t.Fatal(err)
	}
	var st sensitivityState
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	if st.DepthVersion != depthStateVersion || len(st.Buckets) != 6 {
		t.Fatalf("depth state version/buckets = %d/%d", st.DepthVersion, len(st.Buckets))
	}
	for key, rec := range st.Buckets {
		if !rec.Retried || rec.Chunks != 8 || rec.Background != 0.02 || rec.KLD != 0.12 || rec.Error != "" {
			t.Errorf("bucket %s was not a reliable extended measurement: %+v", key, rec)
		}
	}
	var artifact struct {
		Sensitivity *profile.Sensitivity `json:"sensitivity"`
	}
	data, err = os.ReadFile(done.Artifacts[core.StageSolve])
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &artifact); err != nil {
		t.Fatal(err)
	}
	if artifact.Sensitivity == nil || artifact.Sensitivity.Depth == nil {
		t.Fatal("reliable retries were dropped instead of fitting the depth model")
	}
	var baseline, background *fakePPLCall
	retried := 0
	for i := range f.runner.pplCalls {
		call := &f.runner.pplCalls[i]
		if call.chunks != 8 {
			continue
		}
		switch {
		case !call.compare:
			baseline = call
		case strings.Contains(call.model, "background-depth-retry"):
			background = call
		case strings.Contains(call.model, "probe-depth-"):
			retried++
		}
	}
	if baseline == nil || background == nil || retried != 6 {
		t.Fatalf("extended baseline/background/retries = %v/%v/%d", baseline, background, retried)
	}
	baselineLogits := strings.TrimSuffix(baseline.logits, ".partial")
	if baselineLogits == "" || baselineLogits != background.logits || baselineLogits == filepath.Join(done.Config.WorkDir, "baseline-logits-probe.bin") {
		t.Errorf("extended baseline and background did not share separate logits: %+v %+v", baseline, background)
	}
}

func TestDepthProbeFallbackWarns(t *testing.T) {
	for _, test := range []struct {
		name       string
		failRetry  bool
		wantReason string
	}{
		{name: "low-signal", wantReason: "low signal after retry"},
		{name: "retry-error", failRetry: true, wantReason: "retry failed"},
	} {
		t.Run(test.name, func(t *testing.T) {
			f := newDepthFixture(t)
			f.runner.kldForEval = func(path string, chunks int) (float64, bool) { return 0.01, true }
			if test.failRetry {
				f.runner.evalErr = func(model, corpus string) error {
					calls := f.runner.pplCalls
					if strings.Contains(model, "probe-depth-") && len(calls) > 0 && calls[len(calls)-1].chunks == 8 {
						return errors.New("injected extended probe failure")
					}
					return nil
				}
			}
			var out bytes.Buffer
			if err := runDepthFixture(t, f, "depth-warn-"+test.name, &out); err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{"WARNING", "depth 0-0", test.wantReason, "flat depth fallback"} {
				if !strings.Contains(out.String(), want) {
					t.Errorf("warning output lacks %q:\n%s", want, out.String())
				}
			}
		})
	}
}

func TestDepthProbeRetryPropagatesCancellation(t *testing.T) {
	f := newDepthFixture(t)
	f.runner.kldForEval = func(path string, chunks int) (float64, bool) { return 0.01, true }
	f.runner.evalErr = func(model, corpus string) error {
		calls := f.runner.pplCalls
		if strings.Contains(model, "probe-depth-") && len(calls) > 0 && calls[len(calls)-1].chunks == 8 {
			return context.Canceled
		}
		return nil
	}
	if err := runDepthFixture(t, f, "depth-cancel", nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("extended depth retry cancellation = %v, want context.Canceled", err)
	}
}

func TestNoTwoRungKeepsSingleProbe(t *testing.T) {
	f := newFixture(t, 230000)
	finiteF16Payloads(t, f.src)
	f.runner.kldForModel = probeKLD(t)
	r := f.planEffort("sens1", "profiled", nil)
	e := f.engine(r)
	e.Extra.NoTwoRung = true
	e.StageLimit = 3
	if err := e.Resume(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got := len(f.runner.evaluated); got != 3 {
		t.Fatalf("KLD evaluations = %d (%v), want 3 without the second rung", got, f.runner.evaluated)
	}
}

func TestProbeValueAddsTail(t *testing.T) {
	e := &Engine{}
	m := orchestrate.EvalMetrics{MeanKLD: 0.02, HasMeanKLD: true, P99KLD: 0.3, HasP99: true}
	if got := e.probeValue(m); math.Abs(got-(0.02+probeTailWeight*0.3)) > 1e-15 {
		t.Errorf("probeValue = %v", got)
	}
	e.Extra.NoTailProbe = true
	if got := e.probeValue(m); got != 0.02 {
		t.Errorf("probeValue without tail = %v, want mean", got)
	}
	e.Extra.NoTailProbe = false
	m.HasP99 = false
	if got := e.probeValue(m); got != 0.02 {
		t.Errorf("probeValue without a reported p99 = %v, want mean", got)
	}
}
