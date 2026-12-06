package gguf

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

type synthTensor struct {
	name   string
	dims   []uint64
	typeID uint32
}

func writeSynthGGUF(t *testing.T, path string, kvs map[string]any, tensors []synthTensor) {
	t.Helper()
	var b bytes.Buffer
	w32 := func(v uint32) { binary.Write(&b, binary.LittleEndian, v) }
	w64 := func(v uint64) { binary.Write(&b, binary.LittleEndian, v) }
	wstr := func(s string) { w64(uint64(len(s))); b.WriteString(s) }

	w32(magicGGUF)
	w32(3)
	w64(uint64(len(tensors)))
	w64(uint64(len(kvs)))
	for k, v := range kvs {
		wstr(k)
		switch val := v.(type) {
		case string:
			w32(tString)
			wstr(val)
		case uint32:
			w32(tUint32)
			w32(val)
		case uint64:
			w32(tUint64)
			w64(val)
		default:
			t.Fatalf("unsupported kv type %T", v)
		}
	}
	for _, ts := range tensors {
		wstr(ts.name)
		w32(uint32(len(ts.dims)))
		for _, d := range ts.dims {
			w64(d)
		}
		w32(ts.typeID)
		w64(0) // offset
	}
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestDetectEngramFromTensors(t *testing.T) {
	tensors := []Tensor{
		{Name: "token_embd.weight", TypeName: "q4_k", Elements: 1000, Bytes: 560},
		{Name: "blk.0.engram_gate.weight", TypeName: "f32", Elements: 256, Bytes: 1024},
		{Name: "per_layer_model_proj.weight", TypeName: "f16", Elements: 2048, Bytes: 4096},
		{Name: "per_layer_token_embd.weight", TypeName: "q8_0", Elements: 20_000_000_000, Bytes: 21_250_000_000},
	}
	info := DetectEngramFromTensors(tensors)
	if info == nil || !info.HasEngram {
		t.Fatalf("expected engram info, got %#v", info)
	}
	if info.TensorName != "per_layer_token_embd.weight" {
		t.Errorf("tensor = %q, want per_layer_token_embd.weight", info.TensorName)
	}
	if info.Pattern != "per_layer_token_embd" {
		t.Errorf("pattern = %q, want per_layer_token_embd", info.Pattern)
	}
	if info.Bytes != 21_250_000_000 || info.Parameters != 20_000_000_000 {
		t.Errorf("bytes/params = %d/%d", info.Bytes, info.Parameters)
	}
	if info.Quant != "Q8_0" {
		t.Errorf("quant = %q, want Q8_0", info.Quant)
	}
}

func TestDetectEngramFromTensorsAlternateNamesAndNone(t *testing.T) {
	alt := DetectEngramFromTensors([]Tensor{
		{Name: "ple_ngram_embd.weight", TypeName: "iq4_nl", Elements: 10_000_000, Bytes: 5_625_000},
	})
	if alt == nil || !alt.HasEngram || alt.Pattern != "ple_ngram_embd" || alt.Quant != "IQ4_NL" {
		t.Fatalf("unexpected alt engram info: %#v", alt)
	}

	none := DetectEngramFromTensors([]Tensor{
		{Name: "token_embd.weight", Bytes: 1000},
		{Name: "blk.0.attn_q.weight", Bytes: 2000},
		{Name: "blk.0.engram_gate.weight", Bytes: 512},
	})
	if none != nil {
		t.Fatalf("expected nil for non-engram tensors, got %#v", none)
	}
}

func TestDetectEngramMetadata(t *testing.T) {
	q4 := DetectEngramMetadata("qwen4_moe", map[string]any{
		"qwen4_moe.embedding_length_per_layer": uint32(256),
	})
	if q4 == nil || !q4.HasEngram || q4.Pattern != DefaultEngramTensorPattern {
		t.Fatalf("expected engram metadata for qwen4_moe: %#v", q4)
	}

	gemma4 := DetectEngramMetadata("gemma4", map[string]any{
		"gemma4.embedding_length_per_layer": uint32(256),
	})
	if gemma4 == nil || !gemma4.HasEngram {
		t.Fatalf("expected engram metadata for gemma4 with per-layer embd: %#v", gemma4)
	}

	plain := DetectEngramMetadata("llama", map[string]any{
		"llama.block_count": uint32(32),
	})
	if plain != nil {
		t.Fatalf("expected nil for plain llama, got %#v", plain)
	}
}

func TestDetectEngramFilesAcrossSplitShards(t *testing.T) {
	dir := t.TempDir()
	shard1 := filepath.Join(dir, "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf")
	shard2 := filepath.Join(dir, "Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf")

	// Shard 1 has architecture metadata and transformer weights only.
	writeSynthGGUF(t, shard1, map[string]any{
		"general.architecture":  "qwen4_moe",
		"qwen4_moe.block_count": uint32(40),
	}, []synthTensor{
		{name: "blk.0.attn_q.weight", dims: []uint64{4096, 4096}, typeID: 12}, // q4_k
	})
	// Shard 2 holds the Engram / PLE lookup table tensor.
	writeSynthGGUF(t, shard2, map[string]any{}, []synthTensor{
		{name: "per_layer_token_embd.weight", dims: []uint64{256, 1024}, typeID: 8}, // q8_0: 8192 blocks * 34 bytes
	})

	md, err := ParseFile(shard1)
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	info := DetectEngramFiles([]string{shard1, shard2}, md)
	if info == nil || !info.HasEngram {
		t.Fatalf("expected split shard engram detection, got %#v", info)
	}
	wantBytes := uint64(256*1024/32) * 34
	if info.Bytes != wantBytes {
		t.Errorf("bytes = %d, want %d", info.Bytes, wantBytes)
	}
	if info.Quant != "Q8_0" || info.Pattern != "per_layer_token_embd" {
		t.Errorf("unexpected engram fields: %#v", info)
	}
}

func TestEstimatedEngramBytes(t *testing.T) {
	if got := EstimatedEngramBytes(nil, 40<<30); got != 0 {
		t.Errorf("nil info = %d, want 0", got)
	}
	exact := &EngramInfo{HasEngram: true, Bytes: 14 << 30}
	if got := EstimatedEngramBytes(exact, 40<<30); got != 14<<30 {
		t.Errorf("exact = %d, want %d", got, int64(14<<30))
	}
	heuristic := &EngramInfo{HasEngram: true}
	if got := EstimatedEngramBytes(heuristic, 40<<30); got != (40<<30)*35/100 {
		t.Errorf("heuristic = %d, want 35%% of total", got)
	}
}
