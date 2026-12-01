package runtimes

import (
	"regexp"
	"strconv"
	"strings"
)

var (
	buildTagRe = regexp.MustCompile(`(?i)\bb(\d{4,6})\b`)
	verNumRe   = regexp.MustCompile(`(?i)version:\s*(\d{4,6})\b`)
)

// MinLoopedBuild is the first official llama.cpp release carrying mainline
// looped transformer support (PR #32694, inkling2_loop).
const MinLoopedBuild = 12600

// ParseBuildNumber extracts the numeric llama.cpp build ID (e.g. 12642 from
// "b12642" or "version: 12642 (abcdef)"). Returns 0 if unparseable (e.g. a
// custom build without a version string or a diffusion runtime).
func ParseBuildNumber(build, releaseID, versionOutput string) int {
	for _, s := range []string{build, releaseID} {
		if m := buildTagRe.FindStringSubmatch(strings.TrimSpace(s)); len(m) == 2 {
			if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
				return n
			}
		}
	}
	if m := verNumRe.FindStringSubmatch(versionOutput); len(m) == 2 {
		if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
			return n
		}
	}
	if m := buildTagRe.FindStringSubmatch(versionOutput); len(m) == 2 {
		if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
			return n
		}
	}
	return 0
}

// SupportsLoopedModels reports whether a runtime build is known to include
// mainline llama.cpp looped transformer support (b12600+).
func SupportsLoopedModels(buildNumber int, isDiffusion bool) bool {
	if isDiffusion {
		return false
	}
	return buildNumber >= MinLoopedBuild
}
