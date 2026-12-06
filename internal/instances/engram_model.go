package instances

import (
	"encoding/json"
	"os"
	"path/filepath"

	"github.com/openinfer/openinfer-studio/internal/gguf"
	"github.com/openinfer/openinfer-studio/internal/models"
)

// modelShardPaths collects unique non-projector shard paths for a model.
func modelShardPaths(mdl *models.Model) []string {
	if mdl == nil {
		return nil
	}
	var shards []string
	seen := map[string]bool{}
	projClean := ""
	if mdl.ProjectorPath != "" {
		projClean = filepath.Clean(mdl.ProjectorPath)
	}
	addShard := func(p string) {
		if p == "" {
			return
		}
		c := filepath.Clean(p)
		if c == projClean || seen[c] {
			return
		}
		seen[c] = true
		shards = append(shards, p)
	}
	addShard(mdl.PrimaryPath)
	for _, f := range mdl.Files {
		addShard(f)
	}
	return shards
}

// ModelEngramInfo extracts Engram / Per-Layer Embedding metadata for a library
// model. Prefers stored metadata when it already carries exact tensor bytes;
// otherwise inspects the GGUF tensor tables across all model shards (headers
// only — no weight payloads) and falls back to header metadata / architecture.
func ModelEngramInfo(mdl *models.Model, liveMD *gguf.Metadata) *gguf.EngramInfo {
	if mdl == nil {
		if liveMD != nil && liveMD.Engram != nil && liveMD.Engram.HasEngram {
			return liveMD.Engram
		}
		return nil
	}
	var meta struct {
		Engram *gguf.EngramInfo `json:"engram"`
	}
	_ = json.Unmarshal(mdl.Metadata, &meta)
	if meta.Engram != nil && meta.Engram.HasEngram && meta.Engram.Bytes > 0 {
		cp := *meta.Engram
		if cp.Pattern == "" {
			cp.Pattern = gguf.DefaultEngramTensorPattern
		}
		return &cp
	}

	shards := modelShardPaths(mdl)

	if live := gguf.DetectEngramFiles(shards, liveMD); live != nil && live.HasEngram {
		return live
	}
	if meta.Engram != nil && meta.Engram.HasEngram {
		cp := *meta.Engram
		if cp.Pattern == "" {
			cp.Pattern = gguf.DefaultEngramTensorPattern
		}
		return &cp
	}
	return gguf.DetectEngramMetadata(mdl.Architecture, nil)
}

// EstimateModel computes the memory projection and resolves automatic Engram
// placement for a library model and load settings against detected VRAM and
// available system RAM. Shared by /estimate, /preview, and Start so all three
// always agree.
func EstimateModel(mdl *models.Model, s LoadSettings, vram, ramAvail uint64) (Estimate, *gguf.EngramInfo) {
	if mdl == nil {
		return Estimate{}, nil
	}
	var meta struct {
		BlockCount            uint32           `json:"block_count"`
		HeadCountKV           uint32           `json:"head_count_kv"`
		HeadCountKVLayers     []uint32         `json:"head_count_kv_layers"`
		HeadDim               uint32           `json:"head_dim"`
		ValueDim              uint32           `json:"value_dim"`
		HeadDimSWA            uint32           `json:"head_dim_swa"`
		ValueDimSWA           uint32           `json:"value_dim_swa"`
		SlidingWindow         uint32           `json:"sliding_window"`
		SlidingWindowPattern  []bool           `json:"sliding_window_pattern"`
		SharedKVLayers        uint32           `json:"shared_kv_layers"`
		FullAttentionInterval uint32           `json:"full_attention_interval"`
		SSMStateSize          uint32           `json:"ssm_state_size"`
		SSMInnerSize          uint32           `json:"ssm_inner_size"`
		EmbeddingLength       uint32           `json:"embedding_length"`
		HasVision             bool             `json:"has_vision"`
		HasAudio              bool             `json:"has_audio"`
		HasMTP                bool             `json:"has_mtp"`
		NextnPredictLayers    uint32           `json:"nextn_predict_layers"`
		SpeculativeDraft      bool             `json:"speculative_draft"`
		IsEmbedding           bool             `json:"is_embedding"`
		IsReranker            bool             `json:"is_reranker"`
		Loop                  *gguf.LoopInfo   `json:"loop"`
		Engram                *gguf.EngramInfo `json:"engram"`
	}
	_ = json.Unmarshal(mdl.Metadata, &meta)

	// Prefer a live GGUF header parse for architecture/KV fields. Library
	// metadata_json can lag behind parser improvements (SWA, hybrid, looped, engram, mtp, etc.).
	var liveMD *gguf.Metadata
	if mdl.PrimaryPath != "" {
		if md, err := gguf.ParseFile(mdl.PrimaryPath); err == nil {
			md.ApplySpeculativeFlags(mdl.PrimaryPath)
			liveMD = md
			if md.BlockCount > 0 {
				meta.BlockCount = md.BlockCount
			}
			if md.HeadCountKV > 0 {
				meta.HeadCountKV = md.HeadCountKV
			}
			if len(md.HeadCountKVLayers) > 0 {
				meta.HeadCountKVLayers = md.HeadCountKVLayers
			}
			if md.HeadDim > 0 {
				meta.HeadDim = md.HeadDim
			}
			if md.ValueDim > 0 {
				meta.ValueDim = md.ValueDim
			}
			meta.HeadDimSWA = md.HeadDimSWA
			meta.ValueDimSWA = md.ValueDimSWA
			meta.SlidingWindow = md.SlidingWindow
			meta.SlidingWindowPattern = md.SlidingWindowPattern
			meta.SharedKVLayers = md.SharedKVLayers
			meta.FullAttentionInterval = md.FullAttentionInterval
			meta.SSMStateSize = md.SSMStateSize
			meta.SSMInnerSize = md.SSMInnerSize
			if md.Embedding > 0 {
				meta.EmbeddingLength = md.Embedding
			}
			if md.Loop != nil {
				meta.Loop = md.Loop
			}
			if md.HasMTP {
				meta.HasMTP = true
			}
			if md.NextnPredictLayers > meta.NextnPredictLayers {
				meta.NextnPredictLayers = md.NextnPredictLayers
			}
			if md.SpeculativeDraft {
				meta.SpeculativeDraft = true
			}
		}
	}

	offload := s.GPUOffload != "none"
	var proj int64
	if mdl.ProjectorPath != "" {
		if st, err := os.Stat(mdl.ProjectorPath); err == nil {
			proj = st.Size()
		}
	}
	var draftWeights int64
	if s.DraftModel != "" {
		if st, err := os.Stat(s.DraftModel); err == nil {
			draftWeights = st.Size()
		}
	}

	// Resolve offloaded layer count for GPU/CPU placement.
	offloaded := meta.BlockCount
	switch s.GPUOffload {
	case "none":
		offloaded = 0
	case "custom":
		if s.GPULayers > 0 {
			offloaded = uint32(s.GPULayers)
		} else {
			offloaded = 0
		}
		if meta.BlockCount > 0 && offloaded > meta.BlockCount {
			offloaded = meta.BlockCount
		}
	default: // auto|all
		if meta.BlockCount == 0 {
			offloaded = 999 // full-offload sentinel when layer count unknown
		}
	}

	var loopStart, loopEnd, loopCount uint32
	if meta.Loop != nil && meta.Loop.IsLooped {
		loopStart = meta.Loop.CoreStart
		loopEnd = meta.Loop.CoreEnd
		loopCount = meta.Loop.LoopCount
	}
	if s.LoopCount > 0 && loopCount > 0 {
		loopCount = uint32(s.LoopCount)
	}

	engram := ModelEngramInfo(mdl, liveMD)
	totalModelWeights := maxInt64(0, mdl.SizeBytes-proj)
	engramBytes := gguf.EstimatedEngramBytes(engram, totalModelWeights)
	coreWeights := maxInt64(0, totalModelWeights-engramBytes)

	est := EstimateMemory(EstimateInput{
		Weights: coreWeights, EngramBytes: engramBytes, EngramOffload: s.EngramOffload,
		DraftWeights: draftWeights, Projector: proj,
		Layers: meta.BlockCount, KVHeads: meta.HeadCountKV,
		HeadCountKVLayers: meta.HeadCountKVLayers,
		HeadDim:           meta.HeadDim, ValueDim: meta.ValueDim,
		HeadDimSWA: meta.HeadDimSWA, ValueDimSWA: meta.ValueDimSWA,
		SlidingWindow: meta.SlidingWindow, SlidingWindowPattern: meta.SlidingWindowPattern,
		SharedKVLayers: meta.SharedKVLayers, FullAttentionInterval: meta.FullAttentionInterval,
		SSMStateSize: meta.SSMStateSize, SSMInnerSize: meta.SSMInnerSize,
		EmbeddingLength: meta.EmbeddingLength,
		LoopStart:       loopStart, LoopEnd: loopEnd, LoopCount: loopCount,
		Ctx: s.ContextLength, ModelContext: mdl.ContextLength,
		CacheK: s.CacheTypeK, CacheV: s.CacheTypeV,
		Slots: s.Parallel, BatchSize: s.BatchSize, UBatchSize: s.UBatchSize,
		GPUOffload: offload, OffloadedLayers: offloaded,
		VRAM: vram, RAM: ramAvail,
		HasVision: meta.HasVision, HasAudio: meta.HasAudio,
		NoMmproj: s.NoMmproj, NoMmprojOffload: s.NoMmprojOffload,
		FlashAttention: s.FlashAttention,
	})
	if !meta.SpeculativeDraft && !meta.IsEmbedding && !meta.IsReranker {
		hasMTP := meta.HasMTP || meta.NextnPredictLayers > 0
		nextn := meta.NextnPredictLayers
		if !hasMTP || nextn == 0 {
			if found, n := gguf.DetectMTPFiles(modelShardPaths(mdl), liveMD); found {
				hasMTP = true
				if n > nextn {
					nextn = n
				}
			}
		}
		est.HasMTP = hasMTP
		est.NextnPredictLayers = nextn
	}
	return est, engram
}
