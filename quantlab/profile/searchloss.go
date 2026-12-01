package profile

import (
	"time"

	"quantlab/core"
	"quantlab/kld"
)

// IngestKLDHistory deliberately does not populate CandidateLoss. Search steps
// measure KLD relative to the incumbent mixed profile; attributing that delta
// to a tensor/dtype as an absolute per-weight loss mixes units and can replace
// genuine absolute measurements. Accepted promotions remain search evidence,
// not calibration samples. The signature is retained for pipeline compatibility.
func IngestKLDHistory(c *Cache, history []kld.Step, groups []core.MoveGroup, elements map[string]uint64, runID string, at time.Time) (int, error) {
	return 0, nil
}
