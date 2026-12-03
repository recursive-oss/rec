package main

import (
	"fmt"
	"path/filepath"
	"strconv"
)

func launchCommand(p Paths, m Manifest, runtimeDir, model string, port int) (string, []string, []string) {
	extra := []string{"HF_HUB_OFFLINE=1", "TOKENIZERS_PARALLELISM=false"}
	args := []string{
		"serve", m.Model, "--model-dir", filepath.Dir(model), "--manifest", model,
		"--port", strconv.Itoa(port), "--context-limit", strconv.Itoa(m.Context),
		"--api-key-file", filepath.Join(p.Config, "api-key"),
	}
	if m.Engine == "cuda" {
		extra = append(extra, "TRITON_CACHE_DIR="+filepath.Join(p.Data, "triton-cache"))
	}
	return filepath.Join(runtimeDir, m.server()), args, extra
}

func checkAppleChip(name string) error {
	for _, chip := range []string{"Apple M4 Pro", "Apple M4 Max", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra"} {
		if name == chip {
			return nil
		}
	}
	return fmt.Errorf("Flint requires an Apple M4 Pro, M4 Max, M5 Pro, M5 Max or M5 Ultra; detected %s", name)
}
