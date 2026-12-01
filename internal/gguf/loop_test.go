package gguf

import "testing"

func TestDetectLoopInkling2(t *testing.T) {
	raw := map[string]any{
		"inkling2_loop.loop.start":     uint32(6),
		"inkling2_loop.loop.end":       uint32(18),
		"inkling2_loop.loop.count":     uint32(3),
		"inkling2_loop.loop.gate_rank": uint32(64),
		"inkling2_loop.loop.varying":   false,
	}
	info := DetectLoop("inkling2_loop", 24, raw)
	if info == nil || !info.IsLooped {
		t.Fatalf("expected looped info, got %#v", info)
	}
	if info.CoreStart != 6 || info.CoreEnd != 18 || info.LoopCount != 3 {
		t.Fatalf("unexpected bounds: %#v", info)
	}
	if info.PhysicalLayers != 24 || info.EffectiveLayers != 48 {
		t.Fatalf("expected 24 physical -> 48 effective layers, got %d -> %d", info.PhysicalLayers, info.EffectiveLayers)
	}
	if info.GateRank != 64 {
		t.Fatalf("expected gate_rank=64, got %d", info.GateRank)
	}
	if info.MinRuntimeBuild != 12600 {
		t.Fatalf("expected min build 12600, got %d", info.MinRuntimeBuild)
	}
}

func TestDetectLoopOuro(t *testing.T) {
	raw := map[string]any{
		"ouro.total_ut_steps": uint32(4),
	}
	info := DetectLoop("ouro", 24, raw)
	if info == nil || !info.IsLooped {
		t.Fatalf("expected looped info for ouro, got %#v", info)
	}
	if info.CoreStart != 0 || info.CoreEnd != 24 || info.LoopCount != 4 {
		t.Fatalf("unexpected ouro bounds: %#v", info)
	}
	if info.EffectiveLayers != 96 {
		t.Fatalf("expected 96 effective layers, got %d", info.EffectiveLayers)
	}
}

func TestDetectLoopSequentialIsNil(t *testing.T) {
	raw := map[string]any{
		"llama.block_count": uint32(32),
	}
	if info := DetectLoop("llama", 32, raw); info != nil {
		t.Fatalf("expected nil for sequential model, got %#v", info)
	}
}

func TestNeedsJinjaLooped(t *testing.T) {
	if !NeedsJinja("inkling2_loop", false) {
		t.Fatalf("expected inkling2_loop to require jinja")
	}
	if !NeedsJinja("ouro", false) {
		t.Fatalf("expected ouro to require jinja")
	}
}
