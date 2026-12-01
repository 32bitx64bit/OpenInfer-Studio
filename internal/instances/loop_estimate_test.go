package instances

import (
	"strings"
	"testing"
)

func TestEstimateMemoryLoopedInkling2(t *testing.T) {
	base := EstimateInput{
		Weights:         14 << 30,
		Layers:          24,
		KVHeads:         8,
		HeadDim:         128,
		Ctx:             32768,
		Slots:           1,
		GPUOffload:      true,
		OffloadedLayers: 24,
		VRAM:            24 << 30,
		RAM:             64 << 30,
		FlashAttention:  "on",
	}
	seq := EstimateMemory(base)

	looped := base
	looped.LoopStart = 6
	looped.LoopEnd = 18
	looped.LoopCount = 3
	est := EstimateMemory(looped)

	// 12 non-looped + 12*3 looped = 48 effective layers = 2x KV of 24 sequential layers.
	if est.EffectiveKVLayers != 48 {
		t.Fatalf("expected 48 effective KV layers, got %d", est.EffectiveKVLayers)
	}
	if est.KVCacheBytes != seq.KVCacheBytes*2 {
		t.Fatalf("expected looped KV (%d) == 2x sequential KV (%d)", est.KVCacheBytes, seq.KVCacheBytes)
	}
	if est.LoopKVBytes != seq.KVCacheBytes {
		t.Fatalf("expected LoopKVBytes=%d, got %d", seq.KVCacheBytes, est.LoopKVBytes)
	}
	if est.WeightsBytes != seq.WeightsBytes {
		t.Fatalf("weights should not multiply on looped model: got %d vs %d", est.WeightsBytes, seq.WeightsBytes)
	}
	if !strings.Contains(est.Note, "looped 3× core") {
		t.Fatalf("expected looped note, got %q", est.Note)
	}
}

func TestEstimateMemoryLoopedOuro4x(t *testing.T) {
	base := EstimateInput{
		Weights:         3 << 30,
		Layers:          24,
		KVHeads:         8,
		HeadDim:         128,
		Ctx:             16384,
		Slots:           1,
		GPUOffload:      true,
		OffloadedLayers: 24,
		VRAM:            24 << 30,
		RAM:             64 << 30,
	}
	seq := EstimateMemory(base)

	ouro := base
	ouro.LoopStart = 0
	ouro.LoopEnd = 24
	ouro.LoopCount = 4
	est := EstimateMemory(ouro)

	if est.EffectiveKVLayers != 96 {
		t.Fatalf("expected 96 effective KV layers for 24x4 Ouro, got %d", est.EffectiveKVLayers)
	}
	if est.KVCacheBytes != seq.KVCacheBytes*4 {
		t.Fatalf("expected 4x KV cache for Ouro, got %d vs %d", est.KVCacheBytes, seq.KVCacheBytes)
	}
}

func TestBuildArgsLoopFlagsCapabilityGated(t *testing.T) {
	s := DefaultSettings()
	s.LoopCount = 2
	s.EarlyExitThresh = 0.85

	// Stock runtime without --n-loops / --early-exit-threshold must skip them with warnings.
	brStock := BuildArgs(s, "/m.gguf", "", []string{"ctx-size", "gpu-layers"}, "--ctx-size N --n-gpu-layers N", "127.0.0.1", 8080, "k")
	for _, a := range brStock.Args {
		if a == "--n-loops" || a == "--loop-count" || a == "--early-exit-threshold" {
			t.Fatalf("must not emit unsupported loop flag %s", a)
		}
	}
	if len(brStock.Warnings) < 2 {
		t.Fatalf("expected warnings when skipping unsupported loop flags, got %v", brStock.Warnings)
	}

	// Runtime advertising both flags emits them cleanly.
	help := "--ctx-size N --n-gpu-layers N --n-loops N --early-exit-threshold F"
	brNew := BuildArgs(s, "/m.gguf", "", []string{"ctx-size", "gpu-layers", "n-loops", "early-exit-threshold"}, help, "127.0.0.1", 8080, "k")
	joined := strings.Join(brNew.Args, " ")
	if !strings.Contains(joined, "--n-loops 2") || !strings.Contains(joined, "--early-exit-threshold 0.85") {
		t.Fatalf("expected advertised loop flags in args, got %q", joined)
	}
}
