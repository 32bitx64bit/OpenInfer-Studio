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

func TestComputeUISummaryEngramQwen4(t *testing.T) {
	meta, _ := json.Marshal(map[string]any{
		"block_count":          40,
		"has_mtp":              true,
		"nextn_predict_layers": 2,
		"engram": gguf.EngramInfo{
			HasEngram:  true,
			TensorName: "per_layer_token_embd.weight",
			Pattern:    "per_layer_token_embd",
			Bytes:      14 << 30,
			Quant:      "Q8_0",
		},
	})
	m := Model{
		ID:           "qwen4",
		Alias:        "Qwen4-35B-A3B",
		PrimaryPath:  "/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf",
		Architecture: "qwen4_moe",
		Quantization: "Q4_K_M",
		Modality:     "llm",
		Metadata:     meta,
	}
	s := ComputeUISummary(m)
	if !s.HasEngram || s.Engram == nil || s.Engram.Bytes != 14<<30 {
		t.Fatalf("expected engram summary, got %#v", s)
	}
	if !s.HasMTP || s.NextnPredictLayers != 2 {
		t.Fatalf("expected built-in MTP summary (has_mtp=true, nextn=2), got %#v", s)
	}
	foundEngram, foundMTP := false, false
	for _, b := range s.Badges {
		if b == "Engram" {
			foundEngram = true
		}
		if b == "MTP" {
			foundMTP = true
		}
	}
	if !foundEngram || !foundMTP {
		t.Errorf("expected Engram and MTP badges in %v", s.Badges)
	}
}
