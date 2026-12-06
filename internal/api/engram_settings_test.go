package api

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDecodeSettingsEngramOffload(t *testing.T) {
	for _, tc := range []struct {
		body string
		want string
		ok   bool
	}{
		{`{}`, "", true},
		{`{"engram_offload":"auto"}`, "auto", true},
		{`{"engram_offload":"ram"}`, "ram", true},
		{`{"engram_offload":"SSD"}`, "ssd", true},
		{`{"engram_offload":"gpu"}`, "gpu", true},
		{`{"engram_offload":"nvme"}`, "", false},
	} {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/models/m/load", strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		s, ok := decodeSettings(w, req)
		if ok != tc.ok {
			t.Errorf("body=%s: ok=%v, want %v (status=%d)", tc.body, ok, tc.ok, w.Code)
			continue
		}
		if ok && s.EngramOffload != tc.want {
			t.Errorf("body=%s: EngramOffload=%q, want %q", tc.body, s.EngramOffload, tc.want)
		}
		if !ok && w.Code != http.StatusBadRequest {
			t.Errorf("body=%s: status=%d, want 400", tc.body, w.Code)
		}
	}
}

func TestDecodeSettingsDraftPMin(t *testing.T) {
	for _, tc := range []struct {
		body string
		want float64
		ok   bool
	}{
		{`{}`, 0, true},
		{`{"draft_p_min":0.8}`, 0.8, true},
		{`{"draft_p_min":1}`, 1, true},
		{`{"draft_p_min":-0.1}`, 0, false},
		{`{"draft_p_min":1.2}`, 0, false},
	} {
		req := httptest.NewRequest(http.MethodPost, "/api/v1/models/m/load", strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		s, ok := decodeSettings(w, req)
		if ok != tc.ok {
			t.Errorf("body=%s: ok=%v, want %v (status=%d)", tc.body, ok, tc.ok, w.Code)
			continue
		}
		if ok && s.DraftPMin != tc.want {
			t.Errorf("body=%s: DraftPMin=%v, want %v", tc.body, s.DraftPMin, tc.want)
		}
		if !ok && w.Code != http.StatusBadRequest {
			t.Errorf("body=%s: status=%d, want 400", tc.body, w.Code)
		}
	}
}
