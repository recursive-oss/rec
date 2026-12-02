package main

import (
	"strings"
	"testing"
)

func cudaFixture() Manifest {
	return Manifest{Engine: "cuda", Schema: 1, Model: "flint", Revision: "fixture", OS: "linux", Arch: "arm64", Backend: "cuda", Context: 262144, MaxContext: 262144, MinRAM: 8 << 30, MinVRAM: 24 << 30, GPUFamilies: []string{"NVIDIA GB10"}, MinDriver: "580.1", UnifiedMemory: true, Entry: "profile.json", Files: []File{{Name: "profile.json", URL: "https://example.com/profile.json", Size: 1, SHA256: digest([]byte("x"))}}, RuntimeSHA: digest([]byte("r")), RuntimeFiles: []File{{Name: "rec-cuda", Size: 1, SHA256: digest([]byte("r")), Executable: true}}}
}
func TestCUDAPlatformAndLaunch(t *testing.T) {
	m := cudaFixture()
	if _, err := decodeManifest(mustJSON(t, m)); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*Manifest){
		"wrong OS":       func(m *Manifest) { m.OS = "darwin" },
		"wrong CPU":      func(m *Manifest) { m.Arch = "386" },
		"missing GPU":    func(m *Manifest) { m.GPUFamilies = nil },
		"missing driver": func(m *Manifest) { m.MinDriver = "" },
		"missing VRAM":   func(m *Manifest) { m.MinVRAM = 0 },
		"wrong runtime":  func(m *Manifest) { m.RuntimeFiles[0].Name = "rec-mlx" },
	} {
		t.Run(name, func(t *testing.T) {
			m := cudaFixture()
			change(&m)
			if _, err := decodeManifest(mustJSON(t, m)); err == nil {
				t.Fatal("invalid CUDA profile accepted")
			}
		})
	}
	exe, args, env := launchCommand(Paths{Data: "/data", Config: "/config", State: "/state"}, m, "/runtime", "/model/profile.json", 11500)
	if exe != "/runtime/rec-cuda" || !strings.Contains(strings.Join(args, " "), "--context-limit 262144") || !strings.Contains(strings.Join(env, " "), "TRITON_CACHE_DIR=/data/triton-cache") {
		t.Fatal(exe, args, env)
	}
	if err := checkCUDA(m, 32<<30, []string{"NVIDIA GB10", "N/A", "580.1"}); err != nil {
		t.Fatal(err)
	}
	if err := checkCUDA(m, 16<<30, []string{"NVIDIA GB10", "N/A", "580.1"}); err == nil {
		t.Fatal("insufficient unified memory accepted")
	}
	m.UnifiedMemory = false
	m.GPUFamilies = []string{"NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"}
	m.MinDriver = "617.21"
	for _, row := range []struct {
		memory, driver string
		ok             bool
	}{{"24576", "617.21", true}, {"24575", "617.21", false}, {"24576", "617.20", false}, {"N/A", "617.21", false}, {"24576", "invalid", false}} {
		if (checkCUDA(m, 8<<30, []string{m.GPUFamilies[0], row.memory, row.driver}) == nil) != row.ok {
			t.Fatal(row)
		}
	}
	if checkCUDA(m, 64<<30, []string{"NVIDIA RTX 4090", "24576", "617.21"}) == nil {
		t.Fatal("unqualified GPU accepted")
	}
}
func TestLinuxAvailableMemory(t *testing.T) {
	got, err := availableRAM("MemTotal: 90000 kB\nMemAvailable: 1234 kB\n")
	if err != nil || got != 1234*1024 {
		t.Fatal(got, err)
	}
	for _, s := range []string{"MemTotal: 1000 kB", "MemAvailable: -1 kB", "MemAvailable: 9999999999999999999 kB"} {
		if _, err := availableRAM(s); err == nil {
			t.Fatal("invalid memory accepted")
		}
	}
}

func TestPlatformLaunchOptions(t *testing.T) {
	for _, engine := range []string{"mlx", "cuda"} {
		_, args, env := launchCommand(Paths{Data: "/data", State: "/state"}, Manifest{Engine: engine}, "/runtime", "/model/profile.json", 11500)
		metrics := strings.Contains(strings.Join(args, " "), "--metrics /state/metrics.jsonl")
		cache := strings.Contains(strings.Join(env, " "), "TRITON_CACHE_DIR=/data/triton-cache")
		if metrics || cache != (engine == "cuda") {
			t.Fatalf("%s received incompatible launch options: %v %v", engine, args, env)
		}
	}
}

func TestOpenCodeTargetSelection(t *testing.T) {
	if _, err := selectOpenCodePin(openCodePins, "darwin/arm64"); err != nil {
		t.Fatal(err)
	}
	if _, err := selectOpenCodePin(openCodePins, "linux/arm64"); err == nil {
		t.Fatal("Mac client selected on Linux")
	}
	data := []byte(`{"version":"test","clients":{"linux/arm64":{"tag":"test","name":"opencode-linux-arm64.gz","size":1,"sha256":"` + digest([]byte("x")) + `"}}}`)
	if pin, err := selectOpenCodePin(data, "linux/arm64"); err != nil || pin.Client.Name != "opencode-linux-arm64.gz" {
		t.Fatal(pin, err)
	}
}
