package profile

import "testing"

func TestLoopCoreFactorAndGateProtection(t *testing.T) {
	if got := roleBase("blk.10.loop_gate.weight"); got < 1.4 {
		t.Fatalf("expected high sensitivity for loop_gate, got %v", got)
	}
	if got := roleBase("blk.10.sconv.weight"); got < 1.4 {
		t.Fatalf("expected high sensitivity for sconv, got %v", got)
	}
	if got := LoopCoreFactor("blk.10.ffn_down.weight", 6, 18, 3); got <= 1.2 {
		t.Fatalf("expected core boost > 1.2 for layer inside loop core, got %v", got)
	}
	if got := LoopCoreFactor("blk.2.ffn_down.weight", 6, 18, 3); got != 1.0 {
		t.Fatalf("expected 1.0 outside loop core, got %v", got)
	}
}
