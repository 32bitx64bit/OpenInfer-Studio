package runtimes

import "testing"

func TestParseBuildNumberAndLoopedSupport(t *testing.T) {
	if n := ParseBuildNumber("b12642", "", ""); n != 12642 {
		t.Fatalf("expected 12642, got %d", n)
	}
	if n := ParseBuildNumber("", "b12600", ""); n != 12600 {
		t.Fatalf("expected 12600, got %d", n)
	}
	if n := ParseBuildNumber("", "", "version: 12710 (abcdef12)"); n != 12710 {
		t.Fatalf("expected 12710, got %d", n)
	}
	if !SupportsLoopedModels(12600, false) {
		t.Fatalf("expected b12600 to support looped models")
	}
	if SupportsLoopedModels(12599, false) {
		t.Fatalf("expected b12599 not to support looped models")
	}
	if SupportsLoopedModels(12700, true) {
		t.Fatalf("diffusion runtime should not report LLM looped support")
	}
}
