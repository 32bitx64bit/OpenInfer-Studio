package models

import (
	"encoding/json"
	"testing"

	"github.com/openinfer/openinfer-studio/internal/gguf"
)

func TestComputeUISummaryLoopedChat(t *testing.T) {
	meta, _ := json.Marshal(map[string]any{
		"block_count": 24,
		"has_vision":  true,
		"loop": gguf.LoopInfo{
			IsLooped:        true,
			CoreStart:       6,
			CoreEnd:         18,
			LoopCount:       3,
			PhysicalLayers:  24,
			EffectiveLayers: 48,
			MinRuntimeBuild: 12600,
		},
		"reasoning": gguf.Reasoning{
			Style:       gguf.ReasoningEffort,
			Efforts:     []string{"low", "medium", "high"},
			CanPreserve: true,
		},
	})
	m := Model{
		ID:           "inkling2",
		Alias:        "Inkling-2-Mini",
		PrimaryPath:  "/models/Inkling-2-Mini-OID-Q4_K_XL.gguf",
		Architecture: "inkling2_loop",
		Quantization: "OID-Q4_K_XL",
		Modality:     "llm",
		Metadata:     meta,
	}
	s := ComputeUISummary(m)
	if s.Kind != "chat" || !s.CanChat || !s.IsLooped || !s.NeedsJinja {
		t.Fatalf("unexpected summary: %#v", s)
	}
	if s.MinRuntimeBuild != 12600 || s.Loop == nil || s.Loop.EffectiveLayers != 48 {
		t.Fatalf("expected looped metadata with 48 effective layers and min build 12600: %#v", s)
	}
}
