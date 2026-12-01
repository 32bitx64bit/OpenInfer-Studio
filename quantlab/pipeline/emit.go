package pipeline

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"quantlab/core"
	"quantlab/orchestrate"
	"quantlab/state"
	"quantlab/tensorbank"
)

// RecipeSidecar is the .oid-plan.json recipe written next to the final GGUF:
// everything needed to reproduce the artifact.
type RecipeSidecar struct {
	RunID       string              `json:"runID"`
	ProfileID   string              `json:"profileID"`
	SourcePath  string              `json:"sourcePath"`
	SourceSHA   string              `json:"sourceSHA,omitempty"`
	BudgetBytes uint64              `json:"budgetBytes"`
	TotalBytes  uint64              `json:"totalBytes"`
	Assignments []core.TensorOption `json:"assignments"`
	Tools       state.ToolPaths     `json:"tools"`
	CreatedAt   time.Time           `json:"createdAt"`
}

// GateReport is one acceptance-gate outcome in the run report.
type GateReport struct {
	Metric      core.MetricKind `json:"metric"`
	MaxDelta    float64         `json:"maxDelta"`
	MaxAbsolute float64         `json:"maxAbsolute,omitempty"`
	Measured    bool            `json:"measured"`
	Value       float64         `json:"value,omitempty"`
	Delta       float64         `json:"delta,omitempty"`
	Pass        bool            `json:"pass"`
	// NonIndependent marks a gate measured on the evaluation corpus because
	// Deep had no disjoint final holdout. It never changes Pass by itself.
	NonIndependent bool `json:"nonIndependent,omitempty"`
}

// RunReport is the final JSON summary of a completed run.
type RunReport struct {
	RunID       string       `json:"runID"`
	CreatedAt   time.Time    `json:"createdAt"`
	FinishedAt  time.Time    `json:"finishedAt"`
	Source      reportFile   `json:"source"`
	Output      reportFile   `json:"output"`
	BudgetBytes uint64       `json:"budgetBytes"`
	ProfileID   string       `json:"profileID"`
	Gates       []GateReport `json:"gates,omitempty"`
	GatesPass   bool         `json:"gatesPass"`
	// GatesConfigured reports how many gates the run was configured with.
	// It is 0 only on explicit opt-out ("-gates none"); otherwise unset
	// gates resolve to the effort profile defaults. GatesPass is vacuously
	// true when it is 0.
	GatesConfigured int `json:"gatesConfigured"`
	// FinalValidationNonIndependent reports that a Deep run had no disjoint
	// final holdout, so its gates used evaluation measurements. The flag is
	// informational and does not affect publication by itself.
	FinalValidationNonIndependent bool               `json:"finalValidationNonIndependent,omitempty"`
	Measurements                  []core.Measurement `json:"measurements"`
	Search                        searchSummary      `json:"search"`
}

// searchSummary is retained on the run report so old checkpoints that still
// carry a StageSearch artifact decode. New runs leave it zero.
type searchSummary struct {
	BestProfileID string           `json:"bestProfileID"`
	Steps         int              `json:"steps"`
	Evaluations   int              `json:"evaluations"`
	Attempts      int              `json:"attempts"`
	Budget        int              `json:"evaluationBudget,omitempty"`
	BudgetReached bool             `json:"evaluationBudgetReached,omitempty"`
	FreshMeasured int              `json:"freshMeasured"`
	Pruned        []string         `json:"pruned"`
	Groups        []core.MoveGroup `json:"groups"`
}

type reportFile struct {
	Path           string `json:"path"`
	Bytes          int64  `json:"bytes"`
	EstimatedBytes uint64 `json:"estimatedBytes,omitempty"`
}

// stageEmit publishes the final GGUF with its recipe sidecar and run report,
// then cleans up scratch artifacts. It is idempotent and crash-safe:
//
//   - Sidecar and report are written BEFORE the artifact move (both to
//     deterministic paths, atomically via tmp+rename), so a crash at any
//     point leaves them either absent or complete.
//   - The move is verifiable: if the destination already exists (a crash
//     after the rename) with a size matching the exact planned artifact
//     size, the move is treated as done and never repeated.
//   - The artifact size is hard-checked against BudgetBytes (the FINAL
//     artifact, metadata included) before anything is published.
//   - Quality gates are evaluated into the run report before publication;
//     failures block the model move unless GatesReportOnly is explicitly set.
//   - Scratch cleanup runs only AFTER MarkComplete succeeds; a crash between
//     completion and cleanup is healed by the next resume.
//
// A `quantlab resume` after a crash at ANY point inside this stage therefore
// completes without manual surgery.
func (e *Engine) stageEmit(ctx context.Context) error {
	cfg := e.Run.Config
	final := e.Run.Artifacts[core.StageQuantize]
	base := strings.TrimSuffix(filepath.Base(cfg.SourcePath), filepath.Ext(cfg.SourcePath))
	outName := base + "-" + e.Run.RunID + ".gguf"
	dest := filepath.Join(cfg.OutputDir, outName)
	reportPath := filepath.Join(cfg.OutputDir, base+"-"+e.Run.RunID+".report.json")
	sidecarPath := strings.TrimSuffix(dest, ".gguf") + ".oid-plan.json"

	if e.DryRun {
		e.printf("plan: emit model %s\n", dest)
		e.printf("plan: emit recipe %s\n", sidecarPath)
		e.printf("plan: emit report %s\n", reportPath)
		return e.complete(core.StageEmit, "")
	}
	if final == "" {
		return fmt.Errorf("pipeline: no final artifact to emit")
	}

	// Resolve the source of the artifact bytes: normally the staged final
	// GGUF, but after a crash-after-move only the destination exists.
	emitSrc := final
	finalStat, finalErr := os.Stat(final)
	if finalErr != nil {
		if !os.IsNotExist(finalErr) {
			return finalErr
		}
		// Crash between the rename and the stage checkpoint: the move
		// already happened. Verify the destination before trusting it.
		dstStat, dstErr := os.Stat(dest)
		if dstErr != nil {
			return fmt.Errorf("pipeline: emit crashed: neither staged artifact %s nor destination %s exists", final, dest)
		}
		if err := e.verifyEmitted(dest, uint64(dstStat.Size())); err != nil {
			return fmt.Errorf("pipeline: emit crashed and destination is not recoverable: %w", err)
		}
		emitSrc = dest
		finalStat = dstStat
	}

	// BudgetBytes caps the complete final artifact. Hard-fail before any
	// mutation/publishing.
	if uint64(finalStat.Size()) > cfg.BudgetBytes {
		return fmt.Errorf("pipeline: final artifact %s is %d bytes, exceeding budget %d (budget covers the complete file: header, metadata, tensor info, padding, payload)",
			emitSrc, finalStat.Size(), cfg.BudgetBytes)
	}

	// Deep-effort verification uses its independent final corpus. Gate outcomes
	// land on the report before the default fail-closed publication check.
	if err := e.finalValidation(ctx, emitSrc); err != nil {
		return err
	}

	sidecar := RecipeSidecar{
		RunID:       e.Run.RunID,
		ProfileID:   e.Run.Manifest.ProfileID,
		SourcePath:  cfg.SourcePath,
		SourceSHA:   e.Run.Manifest.SourceSHA,
		BudgetBytes: cfg.BudgetBytes,
		TotalBytes:  e.Run.Manifest.TotalBytes,
		Assignments: e.Run.Manifest.Options,
		Tools:       cfg.Tools,
		CreatedAt:   e.now(),
	}
	caps, err := e.caps(ctx, orchestrate.ToolPerplexity)
	if err != nil {
		return err
	}
	report, err := e.buildReport(emitSrc, finalStat.Size(), caps)
	if err != nil {
		return err
	}
	if err := e.writeJSON(reportPath, &report); err != nil {
		return err
	}
	if !report.GatesPass && !cfg.GatesReportOnly {
		return fmt.Errorf("pipeline: quality gates failed; report written to %s; model not published (use -gates-report-only to override)", reportPath)
	}
	if err := e.writeJSON(sidecarPath, &sidecar); err != nil {
		return err
	}

	// The move itself. Already-done (crash after rename) is detected above;
	// re-running it is harmless anyway (os.Rename overwrites atomically).
	if emitSrc != dest {
		if err := moveFile(emitSrc, dest); err != nil {
			return err
		}
	}
	if err := e.complete(core.StageEmit, dest); err != nil {
		return err
	}

	// Scratch cleanup only after the checkpoint records completion, so a
	// crash before MarkComplete never destroys resumability.
	e.cleanupScratch()

	e.printf("  emitted %s (%d bytes, budget %d, gates pass=%v)\n",
		dest, report.Output.Bytes, cfg.BudgetBytes, report.GatesPass)
	return nil
}

// verifyEmitted checks that a pre-existing destination is exactly the
// artifact this run planned: size must match the exact planned artifact size
// when computable, and never exceed the budget.
func (e *Engine) verifyEmitted(dest string, size uint64) error {
	if size > e.Run.Config.BudgetBytes {
		return fmt.Errorf("%s is %d bytes, over budget %d", dest, size, e.Run.Config.BudgetBytes)
	}
	if e.Run.Bank != nil && e.Run.Manifest != nil {
		if planned, ok := tensorbank.PlannedArtifactSize(e.Run.Bank, e.Run.Manifest); ok && planned != size {
			return fmt.Errorf("%s size %d does not match planned artifact size %d", dest, size, planned)
		}
	}
	return nil
}

// finalValidationID is the measurement profile ID for the independent Deep
// emit-time pass. Its metrics never feed search or refinement.
func finalValidationID(profileID string) string { return profileID + "+final" }

const (
	finalValidationVersion = 1
	finalBaselineID        = "baseline-final"
)

type finalValidationCheckpoint struct {
	Version   int    `json:"version"`
	Signature string `json:"signature"`
}

func (e *Engine) finalValidationMarkerPath() string {
	return filepath.Join(e.workDir(), "final-validation.json")
}
func (e *Engine) finalLogitsPath() string {
	return filepath.Join(e.workDir(), "baseline-logits-final.bin")
}

// deepFinalFallback reports whether a Deep run has no usable independent final
// corpus, so its gates must reuse evaluation measurements and be flagged
// non-independent. A configured-but-missing final corpus still fails closed in
// finalCorpusPath; only an optional/unavailable one counts as a fallback.
func (e *Engine) deepFinalFallback() bool {
	if Effort(e.Run.Config.Effort) != EffortDeep {
		return false
	}
	_, ok, err := e.finalCorpusPath()
	return err == nil && !ok
}

// finalFallbackReason names why Deep has no independent final corpus.
func (e *Engine) finalFallbackReason() string {
	if reason := e.Run.Config.FinalCorpusWarning; reason != "" {
		return reason
	}
	return "no disjoint final corpus (final.txt missing or empty)"
}

// finalCorpusPath returns the disjoint fourth partition. Older runs without
// one retain a warned, non-independent evaluation-gate fallback.
func (e *Engine) finalCorpusPath() (string, bool, error) {
	if Effort(e.Run.Config.Effort) != EffortDeep {
		return "", false, nil
	}
	cfg := e.Run.Config
	path := cfg.FinalCorpus
	if path == "" {
		path = filepath.Join(filepath.Dir(cfg.EvalCorpus), "final.txt")
	}
	st, err := os.Stat(path)
	if err != nil || st.IsDir() || st.Size() == 0 {
		if cfg.FinalCorpus != "" {
			return "", false, fmt.Errorf("pipeline: Deep final corpus %s is missing or empty", path)
		}
		return "", false, nil
	}
	if err := validateDisjointCorpora(cfg.CalibrationCorpus, cfg.SearchCorpus, cfg.EvalCorpus, path); err != nil {
		return "", false, fmt.Errorf("pipeline: Deep final validation: %w", err)
	}
	return path, true, nil
}

func (e *Engine) finalEvalConfig(corpus string) orchestrate.EvalConfig {
	cfg := e.Run.Config
	return orchestrate.EvalConfig{CorpusPath: corpus, CtxSize: cfg.CtxSize,
		Chunks: e.Extra.Chunks, Threads: cfg.Threads, NGPULayers: -1}
}

func (e *Engine) finalValidationSignature(modelPath string, cfg orchestrate.EvalConfig,
	caps *orchestrate.Capabilities) (string, error) {
	modelSHA, err := e.cachedFileSHA(modelPath)
	if err != nil {
		return "", err
	}
	corpusSHA, err := e.cachedFileSHA(cfg.CorpusPath)
	if err != nil {
		return "", err
	}
	toolSHA, err := e.cachedFileSHA(e.Run.Config.Tools.LlamaPerplexity)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	fmt.Fprintf(h, "v=%d\x00profile=%s\x00model=%s\x00corpus=%s\x00corpusSHA=%s\x00tool=%s\x00version=%s\x00ctx=%d\x00chunks=%d\x00threads=%d\x00ngl=%d\x00seed=%d",
		finalValidationVersion, e.Run.BestProfileID, modelSHA, cfg.CorpusPath, corpusSHA, toolSHA,
		caps.Version, cfg.CtxSize, cfg.Chunks, cfg.Threads, cfg.NGPULayers, cfg.Seed)
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

func (e *Engine) finalMeasurementsComplete(cfg orchestrate.EvalConfig, caps *orchestrate.Capabilities) bool {
	id := finalValidationID(e.Run.BestProfileID)
	for _, required := range []struct {
		profile string
		metric  core.MetricKind
	}{{finalBaselineID, core.MetricPerplexity}, {id, core.MetricPerplexity}, {id, core.MetricKLD}} {
		if _, ok := e.measurementForEval(required.profile, required.metric, cfg, caps); !ok {
			return false
		}
	}
	for _, g := range e.resolvedGates() {
		if g.Metric == core.MetricWorstDomainKLD {
			continue
		}
		if _, ok := e.measurementForEval(id, g.Metric, cfg, caps); !ok {
			return false
		}
	}
	return true
}

func (e *Engine) finalValidationComplete(sig string, cfg orchestrate.EvalConfig,
	caps *orchestrate.Capabilities) bool {
	data, err := os.ReadFile(e.finalValidationMarkerPath())
	if err != nil {
		return false
	}
	var marker finalValidationCheckpoint
	if json.Unmarshal(data, &marker) != nil || marker.Version != finalValidationVersion || marker.Signature != sig {
		return false
	}
	return e.finalMeasurementsComplete(cfg, caps)
}

// finalValidation always performs a fresh baseline and candidate pass on the
// fourth corpus. A valid versioned completion marker is the only resume skip;
// partial, legacy and ordinary evaluation records are never treated as final.
func (e *Engine) finalValidation(ctx context.Context, modelPath string) error {
	corpus, independent, err := e.finalCorpusPath()
	if err != nil {
		return err
	}
	if !independent {
		if Effort(e.Run.Config.Effort) == EffortDeep {
			e.printf("  WARNING: deep validation: %s; gates use non-independent evaluation measurements\n", e.finalFallbackReason())
		}
		return nil
	}
	e.Run.Config.FinalCorpus = corpus
	caps, err := e.caps(ctx, orchestrate.ToolPerplexity)
	if err != nil {
		return err
	}
	evalCfg := e.finalEvalConfig(corpus)
	sig, err := e.finalValidationSignature(modelPath, evalCfg, caps)
	if err != nil {
		return err
	}
	if e.finalValidationComplete(sig, evalCfg, caps) {
		return nil
	}
	// Invalidate every partial final artifact before the fresh pass.
	_ = os.Remove(e.finalValidationMarkerPath())
	baseline, baseProv, err := e.captureBaselineLogits(ctx, evalCfg, caps, e.finalLogitsPath(), "deep final validation baseline")
	if err != nil {
		return err
	}
	if !baseline.HasPPL {
		return fmt.Errorf("pipeline: deep final validation baseline produced no perplexity")
	}
	baseProv.FinalValidation, baseProv.IndependentCorpus = true, true
	if err := e.recordMeasurement(core.Measurement{ProfileID: finalBaselineID,
		Metric: core.MetricPerplexity, Value: baseline.Perplexity,
		Baseline: baseline.Perplexity, Prov: baseProv}); err != nil {
		return err
	}
	m, err := e.evalModel(ctx, evalCfg, caps, modelPath, e.finalLogitsPath())
	if err != nil {
		return fmt.Errorf("pipeline: deep final validation: %w", err)
	}
	if !m.HasMeanKLD || !m.HasPPL {
		return fmt.Errorf("pipeline: deep final validation requires candidate KLD and perplexity")
	}
	prov, err := e.newEvalProvenance(evalCfg, caps)
	if err != nil {
		return err
	}
	prov = provenanceWithTokenCount(prov, m)
	prov.FinalValidation, prov.IndependentCorpus = true, true
	id := finalValidationID(e.Run.BestProfileID)
	add := func(metric core.MetricKind, value, base float64) error {
		return e.recordMeasurement(core.Measurement{ProfileID: id, Metric: metric,
			Value: value, Baseline: base, Delta: value - base, Prov: prov})
	}
	if err := add(core.MetricKLD, m.MeanKLD, 0); err != nil {
		return err
	}
	for _, aux := range []struct {
		metric  core.MetricKind
		value   float64
		present bool
	}{{core.MetricP95KLD, m.P95KLD, m.HasP95}, {core.MetricMaxKLD, m.MaxKLD, m.HasMax},
		{core.MetricCVaRKLD, m.CVaRKLD, m.HasCVaR}, {core.MetricRMSDeltaP, m.RMSDeltaP, m.HasRMS},
		{core.MetricTop1Disagreement, 1 - m.SameTop, m.HasSameTop}} {
		if aux.present {
			if err := add(aux.metric, aux.value, 0); err != nil {
				return err
			}
		}
	}
	if err := add(core.MetricPerplexity, m.Perplexity, baseline.Perplexity); err != nil {
		return err
	}
	e.printf("  deep validation: independent final mean KLD %.6f (p95 %.6f), PPL %.6f\n", m.MeanKLD, m.P95KLD, m.Perplexity)
	complete := e.finalMeasurementsComplete(evalCfg, caps)
	if err := e.Store.Save(e.Run); err != nil {
		return fmt.Errorf("pipeline: deep final validation checkpoint: %w", err)
	}
	if complete {
		if err := e.writeJSON(e.finalValidationMarkerPath(), &finalValidationCheckpoint{
			Version: finalValidationVersion, Signature: sig}); err != nil {
			return fmt.Errorf("pipeline: deep final validation completion marker: %w", err)
		}
	} else {
		e.printf("  WARNING: deep validation: required final gate metrics are missing; pass remains unmarked\n")
	}
	for _, g := range e.resolvedGates() {
		m, ok := e.gateMeasurement(g.Metric, caps)
		if !ok || !g.Passes(m) {
			e.printf("  deep validation: gate %s failed (measured=%v)\n", g.Metric, ok)
		}
	}
	return nil
}

// gateMeasurement reads final-corpus provenance whenever Deep independent
// validation is available. It never substitutes an earlier evaluation PPL or
// KLD for a missing final measurement. The virtual worst-domain metric stays
// on its separately recorded domain holdouts.
func (e *Engine) gateMeasurement(metric core.MetricKind, caps *orchestrate.Capabilities) (core.Measurement, bool) {
	evalCfg := e.finalEvalConfig(e.Run.Config.EvalCorpus)
	if metric == core.MetricWorstDomainKLD {
		domains, err := e.evalableDomainEvalPaths()
		if err != nil || len(domains) == 0 {
			return core.Measurement{}, false
		}
		var max core.Measurement
		haveMax := false
		for domain, corpus := range domains {
			domainCfg := evalCfg
			domainCfg.CorpusPath = corpus
			m, ok := e.measurementForEval(e.Run.BestProfileID, core.DomainMetric(domain), domainCfg, caps)
			if !ok {
				return core.Measurement{}, false
			}
			if !haveMax || m.Delta > max.Delta {
				max = m
				haveMax = true
			}
		}
		max.Metric = core.MetricWorstDomainKLD
		return max, true
	}
	if Effort(e.Run.Config.Effort) == EffortDeep && e.Run.Config.FinalCorpus != "" {
		finalCfg := e.finalEvalConfig(e.Run.Config.FinalCorpus)
		return e.measurementForEval(finalValidationID(e.Run.BestProfileID), metric, finalCfg, caps)
	}
	if corpus, ok, err := e.finalCorpusPath(); err != nil {
		return core.Measurement{}, false
	} else if ok {
		finalCfg := e.finalEvalConfig(corpus)
		return e.measurementForEval(finalValidationID(e.Run.BestProfileID), metric, finalCfg, caps)
	}
	m, ok := e.measurementForEval(e.Run.BestProfileID, metric, evalCfg, caps)
	if ok && e.deepFinalFallback() {
		m.Prov.NonIndependent = true
	}
	return m, ok
}

func (e *Engine) buildReport(path string, size int64, caps *orchestrate.Capabilities) (RunReport, error) {
	cfg := e.Run.Config
	report := RunReport{
		RunID:        e.Run.RunID,
		CreatedAt:    e.Run.CreatedAt,
		FinishedAt:   e.now(),
		BudgetBytes:  cfg.BudgetBytes,
		ProfileID:    e.Run.BestProfileID,
		Measurements: e.Run.Measurements,
		Search:       searchSummary{Steps: len(e.Run.SearchHistory), Groups: e.Run.MoveGroups},
	}
	if st, err := os.Stat(cfg.SourcePath); err == nil {
		report.Source = reportFile{Path: cfg.SourcePath, Bytes: st.Size()}
	}
	report.Output = reportFile{Path: path, Bytes: size}
	if e.Run.Manifest != nil {
		report.Output.EstimatedBytes = e.Run.Manifest.TotalBytes
	}
	if sumPath := e.Run.Artifacts[core.StageSearch]; sumPath != "" {
		if data, err := os.ReadFile(sumPath); err == nil {
			var sum searchSummary
			if err := json.Unmarshal(data, &sum); err == nil {
				report.Search = sum
			}
		}
	}
	gates := e.resolvedGates()
	fallback := e.deepFinalFallback()
	report.FinalValidationNonIndependent = fallback
	report.GatesPass = true
	for _, g := range gates {
		gr := GateReport{Metric: g.Metric, MaxDelta: g.MaxDelta, MaxAbsolute: g.MaxAbsolute}
		// Domain holdouts are separate from evaluation and the final corpus;
		// they are not part of the Deep final-validation independence claim.
		gr.NonIndependent = fallback && g.Metric != core.MetricWorstDomainKLD
		if m, ok := e.gateMeasurement(g.Metric, caps); ok {
			gr.Measured, gr.Value, gr.Delta, gr.Pass = true, m.Value, m.Delta, g.Passes(m)
			gr.NonIndependent = gr.NonIndependent || m.Prov.NonIndependent
		} else if g.Metric == core.MetricWorstDomainKLD {
			// Domain holdouts run during evaluate. A skipped search never
			// measured them; that is not a failed Q3.
			continue
		}
		// Fail-closed: a required gate whose measurement is missing never passes.
		if !gr.Pass {
			report.GatesPass = false
		}
		report.Gates = append(report.Gates, gr)
	}
	report.GatesConfigured = len(report.Gates)
	return report, nil
}

// moveFile renames src to dst, falling back to a copy when the two sit on
// different filesystems.
func moveFile(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	if err := os.Rename(src, dst); err == nil {
		return nil
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	tmp := dst + ".tmp"
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		os.Remove(tmp)
		return err
	}
	if err := out.Sync(); err != nil {
		out.Close()
		os.Remove(tmp)
		return err
	}
	if err := out.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, dst); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Remove(src)
}

// PrintStatus renders a human-readable stage/progress/measurements summary.
func PrintStatus(w io.Writer, r *state.Run) {
	fmt.Fprintf(w, "run %s (schema v%d)\n", r.RunID, r.Version)
	fmt.Fprintf(w, "  created %s, updated %s\n", r.CreatedAt.Format(time.RFC3339), r.UpdatedAt.Format(time.RFC3339))
	c := r.Config
	fmt.Fprintf(w, "  src %s\n", c.SourcePath)
	fmt.Fprintf(w, "  budget %d bytes", c.BudgetBytes)
	if c.TargetBPW > 0 {
		fmt.Fprintf(w, " (target bpw %.3f)", c.TargetBPW)
	}
	fmt.Fprintf(w, ", threads %d, ctx %d\n", c.Threads, c.CtxSize)
	if c.SearchEnabled {
		fmt.Fprintf(w, "  search: enabled, max %d iterations\n", c.MaxSearchIterations)
	} else {
		fmt.Fprintf(w, "  search: disabled\n")
	}
	done := map[core.Stage]bool{}
	for _, s := range r.Completed {
		done[s] = true
	}
	for _, s := range core.StageOrder {
		mark := " "
		if done[s] {
			mark = "x"
		}
		line := fmt.Sprintf("  [%s] %s", mark, s)
		if a := r.Artifacts[s]; a != "" {
			line += " -> " + a
		}
		fmt.Fprintln(w, line)
	}
	if next, ok := r.NextStage(); ok {
		fmt.Fprintf(w, "  next stage: %s (%d/%d complete)\n", next, len(r.Completed), len(core.StageOrder))
	} else {
		fmt.Fprintf(w, "  complete (%d/%d)\n", len(r.Completed), len(core.StageOrder))
	}
	if r.Bank != nil {
		fmt.Fprintf(w, "  bank: %d tensors, %d bytes\n", len(r.Bank.Tensors), r.Bank.TotalBytes())
	}
	if r.Manifest != nil {
		fmt.Fprintf(w, "  manifest: profile %s, %d options, %d bytes\n",
			r.Manifest.ProfileID, len(r.Manifest.Options), r.Manifest.TotalBytes)
	}
	if len(r.Measurements) > 0 {
		fmt.Fprintf(w, "  measurements: %d\n", len(r.Measurements))
		for _, m := range r.Measurements {
			fmt.Fprintf(w, "    %s %s = %.6f (baseline %.6f, delta %.6f)\n",
				m.ProfileID, m.Metric, m.Value, m.Baseline, m.Delta)
		}
	}
	if len(r.SearchHistory) > 0 {
		fmt.Fprintf(w, "  search history: %d steps (best %s)\n", len(r.SearchHistory), r.BestProfileID)
	}
}
