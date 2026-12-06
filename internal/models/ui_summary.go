package models

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/openinfer/openinfer-studio/internal/gguf"
)

// UISummary is the backend-computed classification of a library model so QML
// never needs filename regex heuristics or duplicate arch checks.
type UISummary struct {
	// Kind is one of:
	//   "chat" | "block_diffusion" | "diffusion_image" | "diffusion_video" |
	//   "embedding" | "reranker" | "speculative_draft"
	Kind               string           `json:"kind"`
	Family             string           `json:"family,omitempty"`
	CanChat            bool             `json:"can_chat"`
	CanQuantize        bool             `json:"can_quantize"`
	IsImageGen         bool             `json:"is_image_gen"`
	IsLooped           bool             `json:"is_looped"`
	NeedsJinja         bool             `json:"needs_jinja"`
	HasVision          bool             `json:"has_vision"`
	HasAudio           bool             `json:"has_audio"`
	HasMTP             bool             `json:"has_mtp"`
	NextnPredictLayers uint32           `json:"nextn_predict_layers,omitempty"`
	CanPreserve        bool             `json:"can_preserve_reasoning"`
	SpecType           string           `json:"spec_type,omitempty"`
	Loop               *gguf.LoopInfo   `json:"loop,omitempty"`
	HasEngram          bool             `json:"has_engram"`
	Engram             *gguf.EngramInfo `json:"engram,omitempty"`
	MinRuntimeBuild    int              `json:"min_runtime_build,omitempty"`
	Badges             []string         `json:"badges"`
}

// ComputeUISummary builds a deterministic UI classification from a Model and
// its parsed GGUF/diffusion metadata.
func ComputeUISummary(m Model) *UISummary {
	var meta struct {
		Modality           string           `json:"modality"`
		DiffusionKind      string           `json:"diffusion_kind"`
		SDFamily           string           `json:"sd_family"`
		IsDiffusion        bool             `json:"is_diffusion"`
		IsEmbedding        bool             `json:"is_embedding"`
		IsReranker         bool             `json:"is_reranker"`
		SpeculativeDraft   bool             `json:"speculative_draft"`
		SpecType           string           `json:"spec_type"`
		HasMTP             bool             `json:"has_mtp"`
		NextnPredictLayers uint32           `json:"nextn_predict_layers"`
		Multimodal         bool             `json:"multimodal"`
		HasVision          bool             `json:"has_vision"`
		HasAudio           bool             `json:"has_audio"`
		BlockCount         uint32           `json:"block_count"`
		Reasoning          gguf.Reasoning   `json:"reasoning"`
		Loop               *gguf.LoopInfo   `json:"loop"`
		Engram             *gguf.EngramInfo `json:"engram"`
	}
	if len(m.Metadata) > 0 {
		_ = json.Unmarshal(m.Metadata, &meta)
	}

	out := &UISummary{
		Badges: []string{},
	}

	// Diffusion image/video checkpoints (sd.cpp) vs block-diffusion LMs (DiffusionGemma).
	if IsDiffusionModel(m) && (m.Modality == "diffusion" || meta.Modality == "diffusion" ||
		meta.DiffusionKind != "" || meta.SDFamily != "" || !meta.IsDiffusion) {
		out.IsImageGen = true
		dk := strings.ToLower(strings.TrimSpace(meta.DiffusionKind))
		if dk == "video" {
			out.Kind = "diffusion_video"
			out.Badges = append(out.Badges, "Video")
		} else {
			out.Kind = "diffusion_image"
			out.Badges = append(out.Badges, "Image")
		}
		fam := meta.SDFamily
		if fam == "" {
			fam = DiffusionFamily(m)
		}
		out.Family = fam
		if fam != "" {
			out.Badges = append(out.Badges, fam)
		}
		out.Badges = append(out.Badges, "sd.cpp")
		return out
	}

	// Speculative draft sidecars.
	if meta.SpeculativeDraft || gguf.IsSpeculativeDraftArch(m.Architecture) {
		out.Kind = "speculative_draft"
		st := meta.SpecType
		if st == "" {
			st = string(gguf.SpecTypeForArch(m.Architecture))
		}
		out.SpecType = st
		if st != "" {
			out.Badges = append(out.Badges, strings.TrimPrefix(st, "draft-")+" draft")
		} else {
			out.Badges = append(out.Badges, "Draft")
		}
		return out
	}

	// Embedders / rerankers.
	if meta.IsReranker {
		out.Kind = "reranker"
		out.Badges = append(out.Badges, "Reranker")
		return out
	}
	if meta.IsEmbedding {
		out.Kind = "embedding"
		out.Badges = append(out.Badges, "Embedding")
		return out
	}

	// Chat / autoregressive / looped / block-diffusion LLMs.
	if meta.IsDiffusion {
		out.Kind = "block_diffusion"
		out.Badges = append(out.Badges, "Block-Diffusion")
	} else {
		out.Kind = "chat"
	}
	out.CanChat = true
	out.CanQuantize = strings.HasSuffix(strings.ToLower(m.PrimaryPath), ".gguf")
	out.HasVision = meta.HasVision || (m.ProjectorPath != "" && !meta.HasAudio)
	out.HasAudio = meta.HasAudio
	out.HasMTP = meta.HasMTP || meta.NextnPredictLayers > 0
	out.NextnPredictLayers = meta.NextnPredictLayers
	out.CanPreserve = meta.Reasoning.CanPreserve

	// Looped transformer detection (prefer stored LoopInfo, else arch fallback).
	loop := meta.Loop
	if loop == nil && gguf.IsLoopedArch(m.Architecture) {
		loop = gguf.DetectLoop(m.Architecture, meta.BlockCount, nil)
	}
	if loop != nil && loop.IsLooped {
		out.IsLooped = true
		out.Loop = loop
		out.MinRuntimeBuild = loop.MinRuntimeBuild
		if loop.EffectiveLayers > 0 {
			out.Badges = append(out.Badges, fmt.Sprintf("Looped %d× (%dL)", loop.LoopCount, loop.EffectiveLayers))
		} else {
			out.Badges = append(out.Badges, fmt.Sprintf("Looped %d×", loop.LoopCount))
		}
	}

	// Engram / Per-Layer Embedding detection (prefer stored EngramInfo, else arch fallback).
	engram := meta.Engram
	if engram == nil && gguf.IsEngramArch(m.Architecture) {
		engram = gguf.DetectEngramMetadata(m.Architecture, nil)
	}
	if engram != nil && engram.HasEngram {
		out.HasEngram = true
		out.Engram = engram
		out.Badges = append(out.Badges, "Engram")
	}

	multimodal := m.ProjectorPath != "" || meta.Multimodal || meta.HasVision || meta.HasAudio
	out.NeedsJinja = gguf.NeedsJinja(m.Architecture, multimodal) || meta.Reasoning.Controllable() || meta.Reasoning.CanPreserve

	if m.Quantization != "" {
		out.Badges = append(out.Badges, m.Quantization)
	}
	if out.HasVision && out.HasAudio {
		out.Badges = append(out.Badges, "Vision+Audio")
	} else if out.HasVision {
		out.Badges = append(out.Badges, "Vision")
	} else if out.HasAudio {
		out.Badges = append(out.Badges, "Audio")
	}
	if out.HasMTP {
		out.Badges = append(out.Badges, "MTP")
	}
	if meta.Reasoning.Controllable() {
		out.Badges = append(out.Badges, "Reasoning")
	}
	return out
}
