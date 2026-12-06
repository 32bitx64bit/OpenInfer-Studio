package instances

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/openinfer/openinfer-studio/internal/gguf"
	"github.com/openinfer/openinfer-studio/internal/models"
	"github.com/openinfer/openinfer-studio/internal/runtimes"
)

const engramHelp = testHelp + `
        --slots                  enable /slots endpoint
  -lm,  --load-mode MODE         auto|none|mmap|mlock|mmap+mlock|dio
  -lzm, --lazy-mode MODE         auto|on|off
  -ot,  --override-tensor SPEC   override tensor buffer type
        --no-mmap                disable mmap
        --mlock                  lock model in RAM
`

func engramCaps() []string {
	return append(testCaps(), "slots", "load-mode", "lazy-mode", "override-tensor", "no-mmap", "mlock")
}

func TestEstimateMemoryEngramAutoDefaultRAMOrSSD(t *testing.T) {
	// Qwen 4 class model: 18 GiB core weights + 14 GiB Engram table on 24 GiB GPU.
	base := EstimateInput{
		Weights:         18 << 30,
		EngramBytes:     14 << 30,
		EngramOffload:   "auto",
		Layers:          40,
		KVHeads:         4,
		HeadDim:         128,
		Ctx:             8192,
		Slots:           1,
		GPUOffload:      true,
		OffloadedLayers: 40,
		VRAM:            24 << 30,
		FlashAttention:  "on",
	}

	// Plenty of free RAM (32 GiB; 90% headroom = 28.8 GiB >= 14 GiB) → defaults to RAM offload.
	withRAM := base
	withRAM.RAM = 32 << 30
	estRAM := EstimateMemory(withRAM)
	if estRAM.EngramOffload != "ram" || estRAM.EngramRecommended != "ram" {
		t.Fatalf("expected auto → ram with 32 GiB RAM, got offload=%q rec=%q reason=%q",
			estRAM.EngramOffload, estRAM.EngramRecommended, estRAM.EngramReason)
	}
	if estRAM.CPUBytes != 14<<30 {
		t.Errorf("expected Engram (14 GiB) on CPU RAM, got CPUBytes=%d", estRAM.CPUBytes)
	}
	if estRAM.GPUBytes >= 22<<30 {
		t.Errorf("Engram should not consume GPU VRAM in RAM offload mode, got GPUBytes=%d", estRAM.GPUBytes)
	}
	if !estRAM.Fits || !estRAM.FitsGPU || !estRAM.FitsCPU {
		t.Errorf("expected fits=true on 24 GiB VRAM + 32 GiB RAM, got %+v", estRAM)
	}

	// Tight free RAM (12 GiB; 90% headroom = 10.8 GiB < 14 GiB) → falls back to SSD hot load.
	tightRAM := base
	tightRAM.RAM = 12 << 30
	estSSD := EstimateMemory(tightRAM)
	if estSSD.EngramOffload != "ssd" || estSSD.EngramRecommended != "ssd" {
		t.Fatalf("expected auto → ssd with 12 GiB RAM, got offload=%q rec=%q reason=%q",
			estSSD.EngramOffload, estSSD.EngramRecommended, estSSD.EngramReason)
	}
	if estSSD.CPUBytes != 0 {
		t.Errorf("SSD hot load must not reserve full Engram in resident CPUBytes, got %d", estSSD.CPUBytes)
	}
	if !estSSD.Fits {
		t.Errorf("expected fits=true with SSD hot load on 24 GiB VRAM + 12 GiB RAM, got %+v", estSSD)
	}
	if !strings.Contains(estSSD.Note, "SSD") {
		t.Errorf("expected SSD note, got %q", estSSD.Note)
	}

	// Unified memory (VRAM=0): 18 GiB weights + 14 GiB Engram = 32 GiB > 90% of 32 GiB → SSD;
	// on 64 GiB unified RAM → RAM offload.
	uni32 := base
	uni32.VRAM = 0
	uni32.RAM = 32 << 30
	if e := EstimateMemory(uni32); e.EngramOffload != "ssd" {
		t.Errorf("32 GiB unified memory should default to ssd, got %q", e.EngramOffload)
	}
	uni64 := base
	uni64.VRAM = 0
	uni64.RAM = 64 << 30
	if e := EstimateMemory(uni64); e.EngramOffload != "ram" {
		t.Errorf("64 GiB unified memory should default to ram, got %q", e.EngramOffload)
	}
}

func TestEstimateMemoryEngramExplicitGPU(t *testing.T) {
	in := EstimateInput{
		Weights:         18 << 30,
		EngramBytes:     14 << 30,
		EngramOffload:   "gpu",
		Layers:          40,
		KVHeads:         4,
		HeadDim:         128,
		Ctx:             8192,
		Slots:           1,
		GPUOffload:      true,
		OffloadedLayers: 40,
		VRAM:            24 << 30,
		RAM:             64 << 30,
	}
	est := EstimateMemory(in)
	if est.EngramOffload != "gpu" {
		t.Fatalf("expected gpu, got %q", est.EngramOffload)
	}
	if est.GPUBytes < (18+14)<<30 {
		t.Errorf("expected GPUBytes to include core + engram (>= 32 GiB), got %d", est.GPUBytes)
	}
	if est.FitsGPU || est.Fits {
		t.Errorf("32+ GiB on 24 GiB VRAM must report fits_gpu=false: %+v", est)
	}

	// Same on 48 GiB GPU fits cleanly.
	in.VRAM = 48 << 30
	est48 := EstimateMemory(in)
	if !est48.FitsGPU || !est48.Fits {
		t.Errorf("expected fits on 48 GiB GPU, got %+v", est48)
	}
}

func TestBuildArgsEngramModesAndCapabilityGating(t *testing.T) {
	engram := &gguf.EngramInfo{
		HasEngram:  true,
		TensorName: "per_layer_token_embd.weight",
		Pattern:    "per_layer_token_embd",
		Bytes:      14 << 30,
	}
	caps := engramCaps()

	// 1. SSD hot load (and suppresses conflicting --no-mmap / --mlock with warnings).
	sSSD := DefaultSettings()
	sSSD.EngramOffload = "ssd"
	sSSD.NoMmap = true
	sSSD.MLock = true
	brSSD := BuildArgsWithContext(sSSD, "/m.gguf", "", caps, engramHelp, "127.0.0.1", 8080, "k",
		BuildContext{Backend: runtimes.BackendCUDA, Engram: engram})
	jSSD := strings.Join(brSSD.Args, " ")
	for _, want := range []string{"--load-mode mmap", "--lazy-mode on", "--override-tensor per_layer_token_embd=CPU"} {
		if !strings.Contains(jSSD, want) {
			t.Errorf("SSD mode missing %q in %q", want, jSSD)
		}
	}
	for _, bad := range []string{"--no-mmap", "--mlock"} {
		if strings.Contains(jSSD, bad) {
			t.Errorf("SSD mode must suppress %q: %q", bad, jSSD)
		}
	}
	if len(brSSD.Warnings) < 2 {
		t.Errorf("expected warnings for suppressed --no-mmap/--mlock, got %v", brSSD.Warnings)
	}

	// 2. RAM offload.
	sRAM := DefaultSettings()
	sRAM.EngramOffload = "ram"
	brRAM := BuildArgsWithContext(sRAM, "/m.gguf", "", caps, engramHelp, "127.0.0.1", 8080, "k",
		BuildContext{Backend: runtimes.BackendCUDA, Engram: engram})
	jRAM := strings.Join(brRAM.Args, " ")
	for _, want := range []string{"--lazy-mode off", "--override-tensor per_layer_token_embd=CPU"} {
		if !strings.Contains(jRAM, want) {
			t.Errorf("RAM mode missing %q in %q", want, jRAM)
		}
	}
	if strings.Contains(jRAM, "--load-mode mmap") {
		t.Errorf("RAM mode does not need forced --load-mode mmap: %q", jRAM)
	}

	// 3. Full on GPU across backends + MainGPU + explicit Device override.
	cases := []struct {
		backend string
		mainGPU int
		device  string
		wantOT  string
	}{
		{runtimes.BackendCUDA, -1, "", "per_layer_token_embd=CUDA0"},
		{runtimes.BackendCUDA, 1, "", "per_layer_token_embd=CUDA1"},
		{runtimes.BackendVulkan, -1, "", "per_layer_token_embd=Vulkan0"},
		{runtimes.BackendHIP, -1, "", "per_layer_token_embd=ROCm0"},
		{runtimes.BackendMetal, -1, "", "per_layer_token_embd=MTL0"},
		{runtimes.BackendSYCL, -1, "", "per_layer_token_embd=SYCL0"},
		{runtimes.BackendVulkan, 0, "Vulkan2,Vulkan3", "per_layer_token_embd=Vulkan2"},
	}
	for _, tc := range cases {
		sGPU := DefaultSettings()
		sGPU.EngramOffload = "gpu"
		sGPU.MainGPU = tc.mainGPU
		sGPU.Device = tc.device
		br := BuildArgsWithContext(sGPU, "/m.gguf", "", caps, engramHelp, "127.0.0.1", 8080, "k",
			BuildContext{Backend: tc.backend, Engram: engram})
		j := strings.Join(br.Args, " ")
		if !strings.Contains(j, "--lazy-mode off") || !strings.Contains(j, "--override-tensor "+tc.wantOT) {
			t.Errorf("GPU(%s, main=%d, dev=%q) got %q, want --lazy-mode off + --override-tensor %s",
				tc.backend, tc.mainGPU, tc.device, j, tc.wantOT)
		}
	}

	// 4. GPU Engram requested with CPU-only layer offload falls back to RAM offload with warning.
	sCPU := DefaultSettings()
	sCPU.GPUOffload = "none"
	sCPU.EngramOffload = "gpu"
	brCPU := BuildArgsWithContext(sCPU, "/m.gguf", "", caps, engramHelp, "127.0.0.1", 8080, "k",
		BuildContext{Backend: runtimes.BackendCUDA, Engram: engram})
	jCPU := strings.Join(brCPU.Args, " ")
	if !strings.Contains(jCPU, "--override-tensor per_layer_token_embd=CPU") || len(brCPU.Warnings) == 0 {
		t.Errorf("expected CPU-only fallback to RAM offload with warning, got args=%q warnings=%v", jCPU, brCPU.Warnings)
	}

	// 5. Auto resolves from BuildContext.ResolvedEngram.
	sAuto := DefaultSettings()
	brAuto := BuildArgsWithContext(sAuto, "/m.gguf", "", caps, engramHelp, "127.0.0.1", 8080, "k",
		BuildContext{Backend: runtimes.BackendCUDA, Engram: engram, ResolvedEngram: "ssd", EngramReason: "insufficient free system RAM"})
	if !strings.Contains(strings.Join(brAuto.Args, " "), "--lazy-mode on") {
		t.Errorf("auto resolved to ssd must emit --lazy-mode on: %v", brAuto.Args)
	}

	// 6. Unsupported llama.cpp (missing --lazy-mode) must never emit Engram flags.
	brOld := BuildArgsWithContext(sSSD, "/m.gguf", "", testCaps(), testHelp, "127.0.0.1", 8080, "k",
		BuildContext{Backend: runtimes.BackendCUDA, Engram: engram})
	jOld := strings.Join(brOld.Args, " ")
	for _, bad := range []string{"--lazy-mode", "--load-mode", "--override-tensor"} {
		if strings.Contains(jOld, bad) {
			t.Errorf("unsupported runtime must omit %q: %q", bad, jOld)
		}
	}
	if len(brOld.Warnings) == 0 {
		t.Error("expected warning when skipping Engram offload on unsupported runtime")
	}

	// 7. Non-Engram model with default auto emits nothing and no warnings.
	brPlain := BuildArgsWithContext(DefaultSettings(), "/m.gguf", "", caps, engramHelp, "127.0.0.1", 8080, "k",
		BuildContext{Backend: runtimes.BackendCUDA})
	jPlain := strings.Join(brPlain.Args, " ")
	for _, bad := range []string{"--lazy-mode", "--load-mode", "--override-tensor"} {
		if strings.Contains(jPlain, bad) {
			t.Errorf("non-engram model must not emit %q: %q", bad, jPlain)
		}
	}
	if len(brPlain.Warnings) != 0 {
		t.Errorf("non-engram model should have no warnings, got %v", brPlain.Warnings)
	}
}

func TestEstimateModelSplitsEngramFromWeights(t *testing.T) {
	meta, _ := json.Marshal(map[string]any{
		"block_count":          40,
		"head_count_kv":        4,
		"head_dim":             128,
		"has_mtp":              true,
		"nextn_predict_layers": 1,
		"engram": gguf.EngramInfo{
			HasEngram:  true,
			TensorName: "per_layer_token_embd.weight",
			Pattern:    "per_layer_token_embd",
			Bytes:      14 << 30,
			Quant:      "Q8_0",
		},
	})
	mdl := &models.Model{
		ID:           "qwen4",
		Architecture: "qwen4_moe",
		SizeBytes:    34 << 30, // 20 GiB core + 14 GiB engram
		Metadata:     meta,
	}
	s := DefaultSettings()
	est, info := EstimateModel(mdl, s, 24<<30, 32<<30)
	if info == nil || !info.HasEngram {
		t.Fatalf("expected engram info from model metadata")
	}
	if !est.HasMTP || est.NextnPredictLayers != 1 {
		t.Errorf("expected EstimateModel to report has_mtp=true nextn=1, got (%v, %d)", est.HasMTP, est.NextnPredictLayers)
	}
	if est.WeightsBytes != 20<<30 || est.EngramBytes != 14<<30 {
		t.Errorf("weights/engram = %d/%d, want 20GiB/14GiB", est.WeightsBytes, est.EngramBytes)
	}
	if est.EngramOffload != "ram" {
		t.Errorf("expected auto → ram with 32 GiB free RAM, got %q", est.EngramOffload)
	}

	estTight, _ := EstimateModel(mdl, s, 24<<30, 10<<30)
	if estTight.EngramOffload != "ssd" {
		t.Errorf("expected auto → ssd with 10 GiB free RAM, got %q", estTight.EngramOffload)
	}
}
