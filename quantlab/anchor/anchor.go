// Package anchor resolves structural preservation, hard anchor floors, and
// soft fidelity priors over a tensor bank.
//
// Policy:
//   - Roles are derived from GGUF names the way convert's workKind/layout
//     encode them. Name globs are optional extras, not the sole classifier.
//   - Norms, SSM conv1d, ssm_a (A_log), ssm_dt, and any tensor convert would
//     refuse to map are structurally preserved: they are never quantized.
//     Quantizable linear-attn projections (ssm_out, attn_qkv, attn_gate)
//     receive the same attention soft prior as softmax Q/K/V — convert
//     layout, not a model-family special case.
//   - Embeddings, output heads, per-layer embeddings, tied heads, and MoE
//     routers receive weighted rank-distance soft priors. This preserves
//     rare-token and routing pressure without making tight budgets infeasible.
//     HardAutomaticFloors restores the legacy hard policy. Explicit
//     (user-pinned) and calibration-selected anchors are always hard floors.
//   - Attention projections receive Q5_K; attention V gets an extra Q6_K
//     ValuePrior. FFN down gets a separate DownPrior (Q6 historically;
//     weaker Q4/Q5 at low target bpw). Solvers fold priors into the loss
//     landscape; they never hard-pin those tensors.
package anchor

import (
	"fmt"
	"sort"

	"quantlab/core"
)

// Policy configures automatic anchor derivation. Zero fields fall back to
// DefaultPolicy values.
type Policy struct {
	// EmbeddingPrior / AttentionPrior are the soft preferred minimum dtypes
	// for embeddings+output head and attention projections.
	EmbeddingPrior core.DType
	AttentionPrior core.DType
	// ValuePrior is an additional soft preference for attention V
	// (attn_v / v_proj / wv). It is never a hard floor. Fused qkv is not V.
	ValuePrior core.DType
	// DownPrior is a weaker soft preference for FFN down projections
	// (ffn_down / down_proj / w2). It is never a hard floor and must not
	// replay llama.cpp's "Q6 on every down" reflex at low target bpw.
	DownPrior core.DType
	// EmbeddingWeight / AttentionWeight / ValueWeight / DownWeight scale
	// the soft prior penalty. ExpertDownWeight, when set, replaces
	// DownWeight on MoE expert downs (weaker harvest).
	EmbeddingWeight  float64
	AttentionWeight  float64
	ValueWeight      float64
	DownWeight       float64
	ExpertDownWeight float64
	// RouterFloor is the preferred minimum dtype for MoE routers
	// (ffn_gate_inp); RouterWeight scales its soft rank-distance penalty.
	RouterFloor  core.DType
	RouterWeight float64
	// HardAutomaticFloors restores the legacy policy: automatic embedding,
	// output, per-layer embedding, tied-head, and router floors are hard.
	// Explicit and calibration anchors are hard in either mode.
	HardAutomaticFloors bool
	// EmbeddingFloor is the preferred minimum dtype for token embeddings. Like
	// OutputFloor it exists for generation quality, not corpus KLD: a
	// Q2_K/Q3_XXS embedding table passes a short validation corpus while
	// rare-token rows collapse.
	EmbeddingFloor core.DType
	// OutputFloor is the preferred minimum dtype for lm_head / output.weight
	// (hard only under HardAutomaticFloors). llama.cpp recipes keep this tensor
	// high even at Q2 so huge-vocabulary logit tails stay sharp.
	OutputFloor core.DType
	// Pattern sets; '*' is the only wildcard (see core.Anchor.Matches).
	// AttentionPatterns default empty: softmax-attention priors are attached
	// per tensor from GGUF roles so linear-attn names are not glob-matched.
	EmbeddingPatterns []string
	AttentionPatterns []string
	ValuePatterns     []string
	DownPatterns      []string
	NormPatterns      []string
}

// DefaultPolicy returns the stock automatic-anchor policy.
func DefaultPolicy() Policy {
	return Policy{
		EmbeddingPrior:   core.DTypeQ6_K,
		EmbeddingFloor:   core.DTypeQ6_K,
		AttentionPrior:   core.DTypeQ5_K_T,
		ValuePrior:       core.DTypeQ6_K,
		DownPrior:        core.DTypeQ6_K, // historical: same as ValuePrior when bpw is unset
		EmbeddingWeight:  1.0,
		AttentionWeight:  0.5,
		ValueWeight:      1.0,
		DownWeight:       1.0,
		ExpertDownWeight: 1.0,
		RouterFloor:      core.DTypeQ5_K_T,
		RouterWeight:     1.0,
		OutputFloor:      core.DTypeQ6_K,
		// Exact name: "*token_embd*" would also match gemma3n/gemma4's
		// per_layer_token_embd.weight, a separate (and huge) lookup table
		// that takes the embedding floor but not this soft Q6_K prior.
		EmbeddingPatterns: []string{"token_embd.weight", "*output*"},
		AttentionPatterns: nil, // GGUF-derived softmax-attention names only
		ValuePatterns:     nil, // GGUF-derived attn_v names only
		DownPatterns:      nil, // GGUF-derived ffn_down names only
		NormPatterns:      []string{"*_norm*"},
	}
}

// LegacyPolicy returns DefaultPolicy with automatic floors made hard.
// Explicit and calibration floors are hard under DefaultPolicy too.
func LegacyPolicy() Policy {
	p := DefaultPolicy()
	p.HardAutomaticFloors = true
	return p
}

// PolicyForBPW returns DefaultPolicy adjusted for a compression target.
// bpw <= 0 preserves historical DefaultPolicy (Q6_K on V and on every down).
func PolicyForBPW(bpw float64) Policy {
	return DefaultPolicy().ApplyTargetBPW(bpw)
}

// LegacyPolicyForBPW is PolicyForBPW with legacy hard automatic floors.
func LegacyPolicyForBPW(bpw float64) Policy {
	return LegacyPolicy().ApplyTargetBPW(bpw)
}

// ApplyTargetBPW returns a copy of p with embedding/output floors and
// FFN-down priors scaled to bpw. Embedding and V priors stay Q6_K;
// non-V attention stays Q5_K. The output-head and embedding floors ease
// Q6_K → Q5_K → Q4_K/Q3_K at tighter budgets. Downs are never hard-pinned
// to Q6.
func (p Policy) ApplyTargetBPW(bpw float64) Policy {
	p = p.withDefaults()
	if bpw <= 0 {
		return p
	}
	switch {
	case bpw >= 4.5:
		// Comfortable Q4+ budgets: downs may still prefer Q5 softly.
		p.DownPrior = core.DTypeQ5_K_T
		p.DownWeight = 0.45
		p.ExpertDownWeight = 0.25
	case bpw <= 4.0:
		// Q3-ish (~3.5): do not put Q6_K on every ffn_down. Weak Q4 prior;
		// MoE expert downs weaker still so the body can be harvested.
		p.DownPrior = core.DTypeQ4_K_T
		p.DownWeight = 0.25
		p.ExpertDownWeight = 0.12
		p.EmbeddingFloor = core.DTypeQ4_K_T
		if bpw <= 2.5 {
			p.OutputFloor = core.DTypeQ4_K_T
			p.EmbeddingFloor = core.DTypeQ3_K
		} else {
			p.OutputFloor = core.DTypeQ5_K_T
		}
	default:
		p.DownPrior = core.DTypeQ5_K_T
		p.DownWeight = 0.35
		p.ExpertDownWeight = 0.18
		p.EmbeddingFloor = core.DTypeQ5_K_T
	}
	return p
}

func (p Policy) withDefaults() Policy {
	d := DefaultPolicy()
	if p.EmbeddingPrior == "" {
		p.EmbeddingPrior = d.EmbeddingPrior
	}
	if p.AttentionPrior == "" {
		p.AttentionPrior = d.AttentionPrior
	}
	if p.ValuePrior == "" {
		p.ValuePrior = d.ValuePrior
	}
	if p.DownPrior == "" {
		p.DownPrior = d.DownPrior
	}
	if p.EmbeddingWeight == 0 {
		p.EmbeddingWeight = d.EmbeddingWeight
	}
	if p.AttentionWeight == 0 {
		p.AttentionWeight = d.AttentionWeight
	}
	if p.ValueWeight == 0 {
		p.ValueWeight = d.ValueWeight
	}
	if p.DownWeight == 0 {
		p.DownWeight = d.DownWeight
	}
	if p.ExpertDownWeight == 0 {
		p.ExpertDownWeight = p.DownWeight
	}
	if p.RouterFloor == "" {
		p.RouterFloor = d.RouterFloor
	}
	if p.RouterWeight == 0 {
		p.RouterWeight = d.RouterWeight
	}
	if p.OutputFloor == "" {
		p.OutputFloor = d.OutputFloor
	}
	if p.EmbeddingFloor == "" {
		p.EmbeddingFloor = d.EmbeddingFloor
	}
	if p.EmbeddingPatterns == nil {
		p.EmbeddingPatterns = d.EmbeddingPatterns
	}
	if p.AttentionPatterns == nil {
		p.AttentionPatterns = d.AttentionPatterns
	}
	if p.ValuePatterns == nil {
		p.ValuePatterns = d.ValuePatterns
	}
	if p.DownPatterns == nil {
		p.DownPatterns = d.DownPatterns
	}
	if p.NormPatterns == nil {
		p.NormPatterns = d.NormPatterns
	}
	return p
}

// Prior is a soft preference: tensors matching Pattern should prefer DType or
// better, with the violation penalty scaled by Weight. Priors never forbid an
// assignment; they only shape the loss landscape.
type Prior struct {
	Kind    core.AnchorKind `json:"kind"`
	Pattern string          `json:"pattern"`
	DType   core.DType      `json:"dtype"`
	Weight  float64         `json:"weight"`
	// PolicyFloor marks an automatic floor converted to a soft prior. The
	// calibrated solver applies these rare-token/routing penalties while its
	// measurements replace the ordinary attention/down heuristics.
	PolicyFloor bool `json:"policyFloor,omitempty"`
}

// Set is the resolved anchor view over a specific tensor bank.
type Set struct {
	// Hard floors: explicit/calibration anchors and legacy automatic floors.
	Hard []core.Anchor `json:"hard,omitempty"`
	// Priors: soft preferences for embeddings/output and attention.
	Priors []Prior `json:"priors,omitempty"`
	// NormPatterns identify structurally preserved norm tensors.
	NormPatterns []string `json:"normPatterns,omitempty"`
	// PreservedNames are exact tensor names Derive pinned to float storage
	// (F32 norms/conv/ssm_a/ssm_dt, and unknown names fail-closed).
	PreservedNames []string `json:"preserved,omitempty"`
}

// matchPattern applies core.Anchor glob semantics to a bare pattern.
func matchPattern(pattern, tensorName string) bool {
	return core.Anchor{Pattern: pattern}.Matches(tensorName)
}

// Derive constructs the anchor set for a bank. Explicit, calibration, and
// layout-native router anchors in explicit become hard floors; any other
// user-supplied anchor kind is demoted to a soft prior (weight 1). Automatic
// soft priors for embeddings/output come from pol patterns; attention
// priors (softmax and linear-attn) are attached per tensor from GGUF roles.
// Norms, conv1d, ssm_a, ssm_dt, and unknown tensors are structurally preserved.
func Derive(bank *core.TensorBank, explicit []core.Anchor, pol Policy) (*Set, error) {
	if bank == nil {
		return nil, fmt.Errorf("anchor: nil bank")
	}
	pol = pol.withDefaults()
	if !pol.EmbeddingPrior.Valid() || !pol.AttentionPrior.Valid() || !pol.ValuePrior.Valid() || !pol.DownPrior.Valid() {
		return nil, fmt.Errorf("anchor: invalid prior dtype in policy")
	}
	if pol.RouterFloor != "" && (!pol.RouterFloor.Valid() || !pol.RouterFloor.IsQuant()) {
		return nil, fmt.Errorf("anchor: invalid router floor dtype %q", pol.RouterFloor)
	}
	if pol.OutputFloor != "" && (!pol.OutputFloor.Valid() || !pol.OutputFloor.IsQuant()) {
		return nil, fmt.Errorf("anchor: invalid output floor dtype %q", pol.OutputFloor)
	}
	if pol.EmbeddingFloor != "" && (!pol.EmbeddingFloor.Valid() || !pol.EmbeddingFloor.IsQuant()) {
		return nil, fmt.Errorf("anchor: invalid embedding floor dtype %q", pol.EmbeddingFloor)
	}
	s := &Set{NormPatterns: pol.NormPatterns}
	for _, a := range explicit {
		if err := a.Validate(); err != nil {
			return nil, err
		}
		switch a.Kind {
		case core.AnchorExplicit, core.AnchorCalibration, core.AnchorRouter:
			s.Hard = append(s.Hard, a)
		default:
			pat := a.Pattern
			if pat == "" {
				pat = a.Name
			}
			s.Priors = append(s.Priors, Prior{Kind: a.Kind, Pattern: pat, DType: a.MinDType, Weight: 1.0})
		}
	}
	for _, pat := range pol.EmbeddingPatterns {
		s.Priors = append(s.Priors, Prior{
			Kind: core.AnchorEmbedding, Pattern: pat,
			DType: pol.EmbeddingPrior, Weight: pol.EmbeddingWeight,
		})
	}
	for _, pat := range pol.AttentionPatterns {
		s.Priors = append(s.Priors, Prior{
			Kind: core.AnchorAttention, Pattern: pat,
			DType: pol.AttentionPrior, Weight: pol.AttentionWeight,
		})
	}
	for _, pat := range pol.ValuePatterns {
		s.Priors = append(s.Priors, Prior{
			Kind: core.AnchorAttention, Pattern: pat,
			DType: pol.ValuePrior, Weight: pol.ValueWeight,
		})
	}
	for _, pat := range pol.DownPatterns {
		s.Priors = append(s.Priors, Prior{
			Kind: core.AnchorAttention, Pattern: pat,
			DType: pol.DownPrior, Weight: pol.DownWeight,
		})
	}

	linear := linearAttnLayers(bank)
	// Tied-embedding models have no separate output head: llama.cpp applies
	// output-tensor rules to token_embd in that case, so the embedding floor
	// must be the higher-fidelity of the two or the logit head degrades.
	hasOutput := false
	for _, t := range bank.Tensors {
		if classify(t.Name, linear) == roleOutput {
			hasOutput = true
			break
		}
	}
	embedFloor := pol.EmbeddingFloor
	embedReason := ReasonTokenEmbeddings
	if !hasOutput && pol.OutputFloor != "" {
		// <=: an equal output floor still makes this the output head's
		// anchor, so RelaxEmbeddingFloor can never touch a tied table.
		if embedFloor == "" || Rank(pol.OutputFloor) <= Rank(embedFloor) {
			embedFloor = pol.OutputFloor
			embedReason = "tied token embeddings (output head)"
		}
	}
	var preserved []string
	for _, t := range bank.Tensors {
		role := classify(t.Name, linear)
		switch {
		case t.DType == core.DTypeMXFP4:
			preserved = append(preserved, t.Name)
		case keepFloat(role):
			preserved = append(preserved, t.Name)
		case role == roleAttention, role == roleLinearAttn && t.Quantizable():
			s.Priors = append(s.Priors, Prior{
				Kind: core.AnchorAttention, Pattern: t.Name,
				DType: pol.AttentionPrior, Weight: pol.AttentionWeight,
			})
			if isAttnV(t.Name) {
				s.Priors = append(s.Priors, Prior{
					Kind: core.AnchorAttention, Pattern: t.Name,
					DType: pol.ValuePrior, Weight: pol.ValueWeight,
				})
			}
		case role == roleFFN && isFFNDown(t.Name):
			w := pol.DownWeight
			if isMoEExpert(t.Name) {
				w = pol.ExpertDownWeight
			}
			s.Priors = append(s.Priors, Prior{
				Kind: core.AnchorAttention, Pattern: t.Name,
				DType: pol.DownPrior, Weight: w,
			})
		case role == rolePerLayerEmbed && t.Quantizable() && pol.EmbeddingFloor != "":
			// A separate lookup table, never the output head: the plain
			// embedding preference applies even when token_embd is tied.
			if pol.HardAutomaticFloors {
				s.Hard = append(s.Hard, core.Anchor{
					Kind: core.AnchorExplicit, Name: t.Name,
					MinDType: pol.EmbeddingFloor, Reason: ReasonTokenEmbeddings,
				})
			} else {
				s.Priors = append(s.Priors, Prior{
					Kind: core.AnchorEmbedding, Pattern: t.Name,
					DType: pol.EmbeddingFloor, Weight: pol.EmbeddingWeight, PolicyFloor: true,
				})
			}
		case role == roleEmbed && t.Quantizable() && embedFloor != "":
			if pol.HardAutomaticFloors {
				s.Hard = append(s.Hard, core.Anchor{
					Kind: core.AnchorExplicit, Name: t.Name,
					MinDType: embedFloor, Reason: embedReason,
				})
			} else {
				s.Priors = append(s.Priors, Prior{
					Kind: core.AnchorEmbedding, Pattern: t.Name,
					DType: embedFloor, Weight: pol.EmbeddingWeight, PolicyFloor: true,
				})
			}
		case role == roleOutput && t.Quantizable() && pol.OutputFloor != "":
			if pol.HardAutomaticFloors {
				s.Hard = append(s.Hard, core.Anchor{
					Kind: core.AnchorExplicit, Name: t.Name,
					MinDType: pol.OutputFloor, Reason: "output head",
				})
			} else {
				s.Priors = append(s.Priors, Prior{
					Kind: core.AnchorEmbedding, Pattern: t.Name,
					DType: pol.OutputFloor, Weight: pol.EmbeddingWeight, PolicyFloor: true,
				})
			}
		case role == roleRouter && t.Quantizable():
			if pol.HardAutomaticFloors {
				s.Hard = append(s.Hard, core.Anchor{
					Kind: core.AnchorRouter, Name: t.Name,
					MinDType: pol.RouterFloor, Reason: "moe router",
				})
			} else {
				s.Priors = append(s.Priors, Prior{
					Kind: core.AnchorRouter, Pattern: t.Name,
					DType: pol.RouterFloor, Weight: pol.RouterWeight, PolicyFloor: true,
				})
			}
		case role == roleRouter:
			preserved = append(preserved, t.Name)
		}
	}
	sort.Strings(preserved)
	s.PreservedNames = preserved
	sort.Slice(s.Hard, func(i, j int) bool {
		return s.Hard[i].Pattern+s.Hard[i].Name < s.Hard[j].Pattern+s.Hard[j].Name
	})
	sort.Slice(s.Priors, func(i, j int) bool {
		if s.Priors[i].Pattern != s.Priors[j].Pattern {
			return s.Priors[i].Pattern < s.Priors[j].Pattern
		}
		return s.Priors[i].Kind < s.Priors[j].Kind
	})
	return s, nil
}

// fidelityOrder is the exact-bpw fidelity ordering used by Rank: quant
// dtypes sorted by exact bits-per-weight descending (highest fidelity
// first), with equal-bpw ties broken deterministically by dtype name
// ascending. Recipe labels resolve through their base type's geometry, so a
// recipe label shares its base type's bpw and ranks adjacent to it.
var fidelityOrder = func() []core.DType {
	out := append([]core.DType(nil), core.QuantDTypes...)
	sort.Slice(out, func(i, j int) bool {
		bi, _ := out[i].BitsPerWeight()
		bj, _ := out[j].BitsPerWeight()
		if bi != bj {
			return bi > bj
		}
		return out[i] < out[j]
	})
	return out
}()

var fidelityRank = func() map[core.DType]int {
	m := make(map[core.DType]int, len(fidelityOrder))
	for i, d := range fidelityOrder {
		m[d] = i
	}
	return m
}()

// Rank returns the fidelity rank of d: floats rank above all quants (-1),
// otherwise the position of d in fidelityOrder (0 = highest fidelity).
//
// The order is fidelity-approximate by exact bits-per-weight: dtypes with
// identical bpw (e.g. Q4_K and IQ4_NL, or a recipe label and its base type)
// are ordered among themselves by name, and floors treat anything ranked
// after the floor dtype as lower fidelity — including an equal-bpq sibling
// that sorts later by name.
func Rank(d core.DType) int {
	if !d.IsQuant() {
		return -1
	}
	if r, ok := fidelityRank[d]; ok {
		return r
	}
	return len(fidelityOrder)
}

// ReasonTokenEmbeddings marks the policy hard floor on an untied token
// embedding table (tied tables carry the output-head reason instead).
const ReasonTokenEmbeddings = "token embeddings"

// RelaxEmbeddingFloor lowers a legacy hard token-embedding floor on tensor
// name to d when d is cheaper (ranks after) the current floor. Only the
// untied-embedding policy anchor is touched: output-head, tied-embedding,
// router and explicit floors never move. It reports whether a floor
// changed.
func (s *Set) RelaxEmbeddingFloor(name string, d core.DType, reason string) bool {
	if s == nil || !d.IsQuant() {
		return false
	}
	changed := false
	for i := range s.Hard {
		a := &s.Hard[i]
		if a.Name != name || a.Kind != core.AnchorExplicit || a.Reason != ReasonTokenEmbeddings {
			continue
		}
		if Rank(d) > Rank(a.MinDType) {
			a.MinDType = d
			if reason != "" {
				a.Reason = ReasonTokenEmbeddings + " (" + reason + ")"
			}
			changed = true
		}
	}
	return changed
}

// Floor returns the highest minimum dtype any hard anchor requires for the
// tensor, and whether any hard anchor matched.
func (s *Set) Floor(tensorName string) (core.DType, bool) {
	best := -1
	var floor core.DType
	for _, a := range s.Hard {
		if !a.Matches(tensorName) {
			continue
		}
		idx := Rank(a.MinDType)
		if best == -1 || idx < best {
			best = idx
			floor = a.MinDType
		}
	}
	return floor, best != -1
}

// Preserved reports whether t is structurally preserved: a non-quantizable
// tensor (norm, bias, 1D) or one matching a norm pattern. Preserved tensors
// stay in their current float storage; no anchor or prior applies.
func (s *Set) Preserved(t core.TensorDesc) bool {
	if !t.Quantizable() {
		return true
	}
	// MXFP4 is the native (training) storage of MXFP4 models: keeping it is
	// lossless against the source, requantizing it never is.
	if t.DType == core.DTypeMXFP4 {
		return true
	}
	for _, name := range s.PreservedNames {
		if name == t.Name {
			return true
		}
	}
	for _, pat := range s.NormPatterns {
		if matchPattern(pat, t.Name) {
			return true
		}
	}
	return false
}

// PriorLoss returns the soft penalty for storing t as target. It is zero when
// target is a float, preserved, or at-or-above every matching prior dtype;
// otherwise each violated prior contributes Weight times its normalized rank
// distance.
func (s *Set) PriorLoss(t core.TensorDesc, target core.DType) float64 {
	return s.priorLoss(t, target, false)
}

// PolicyFloorPriorLoss is PriorLoss restricted to automatic floors converted
// to soft priors. Probe-calibrated losses already measure the ordinary role
// heuristics, but not the rare-token and routing risks these floors protect.
func (s *Set) PolicyFloorPriorLoss(t core.TensorDesc, target core.DType) float64 {
	return s.priorLoss(t, target, true)
}

func (s *Set) priorLoss(t core.TensorDesc, target core.DType, policyFloorOnly bool) float64 {
	if !target.IsQuant() || s.Preserved(t) {
		return 0
	}
	rt := Rank(target)
	var pen float64
	for _, p := range s.Priors {
		if policyFloorOnly && !p.PolicyFloor {
			continue
		}
		if !matchPattern(p.Pattern, t.Name) {
			continue
		}
		rp := Rank(p.DType)
		if rt > rp {
			pen += p.Weight * float64(rt-rp) / float64(len(fidelityOrder))
		}
	}
	return pen
}

// Violation describes one hard-floor incompatibility in a profile.
type Violation struct {
	Tensor   string     `json:"tensor"`
	Required core.DType `json:"required"`
	Actual   core.DType `json:"actual"`
}

// Check verifies every assignment in profile respects the hard floors. A
// float target always satisfies any floor. Soft priors are never violations.
func (s *Set) Check(profile *core.Profile) []Violation {
	var out []Violation
	for _, qa := range profile.Assignments {
		floor, ok := s.Floor(qa.TensorName)
		if !ok || !qa.Target.IsQuant() {
			continue
		}
		if Rank(qa.Target) > Rank(floor) {
			out = append(out, Violation{Tensor: qa.TensorName, Required: floor, Actual: qa.Target})
		}
	}
	return out
}
