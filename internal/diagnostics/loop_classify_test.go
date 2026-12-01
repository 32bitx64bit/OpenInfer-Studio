package diagnostics

import (
	"strings"
	"testing"
)

func TestClassifyLoopedArchTooOld(t *testing.T) {
	c := Classify("llama_model_load: error loading model: unknown model architecture: 'inkling2_loop'", 1, false)
	if c.Class != ClassUnsupportedArch {
		t.Fatalf("expected ClassUnsupportedArch, got %q", c.Class)
	}
	if !strings.Contains(c.Suggestion, "b12600") {
		t.Fatalf("expected b12600 upgrade guidance, got %q", c.Suggestion)
	}
}
