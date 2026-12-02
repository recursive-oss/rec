package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"
)

func command(name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	b, e := exec.CommandContext(ctx, name, args...).Output()
	return strings.TrimSpace(string(b)), e
}

func preflight(m Manifest) error {
	if m.Engine == "cuda" {
		return preflightCUDA(m)
	}
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return fmt.Errorf("rec requires an Apple Silicon Mac")
	}
	s, err := command("/usr/sbin/sysctl", "-n", "hw.memsize")
	if err != nil {
		return err
	}
	ram, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return err
	}
	if ram < m.MinRAM {
		return fmt.Errorf("this model requires %d GiB of memory; detected %d GiB", m.MinRAM>>30, ram>>30)
	}
	if m.Model != "flint" {
		return nil
	}
	chip, err := command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
	if err != nil {
		return err
	}
	return checkAppleChip(chip)
}

func versionAtLeast(got, want string) bool {
	a, b := strings.Split(got, "."), strings.Split(want, ".")
	for i := 0; i < len(a) || i < len(b); i++ {
		var x, y int
		var err error
		if i < len(a) {
			x, err = strconv.Atoi(a[i])
			if err != nil {
				return false
			}
		}
		if i < len(b) {
			y, err = strconv.Atoi(b[i])
			if err != nil {
				return false
			}
		}
		if x != y {
			return x > y
		}
	}
	return true
}

func checkCUDA(m Manifest, availableRAM int64, fields []string) error {
	if len(fields) != 3 {
		return fmt.Errorf("unexpected nvidia-smi output")
	}
	name := strings.TrimSpace(fields[0])
	allowed := false
	for _, n := range m.GPUFamilies {
		if name == n {
			allowed = true
		}
	}
	if !allowed {
		return fmt.Errorf("GPU %q is not qualified for this bundle", name)
	}
	var freeBytes int64
	if m.UnifiedMemory {
		// Unified-memory GPUs such as GB10 report N/A for VRAM; they share available system memory.
		freeBytes = availableRAM
	} else {
		free, e := strconv.ParseInt(strings.TrimSpace(fields[1]), 10, 64)
		if e != nil || free < 0 || free > (1<<63-1)/(1024*1024) {
			return fmt.Errorf("cannot determine free GPU memory: %q", fields[1])
		}
		freeBytes = free * 1024 * 1024
	}
	if freeBytes < m.MinVRAM {
		return fmt.Errorf("not enough free GPU memory: need %.1f GB", float64(m.MinVRAM)/1e9)
	}
	if !versionAtLeast(strings.TrimSpace(fields[2]), m.MinDriver) {
		return fmt.Errorf("NVIDIA driver %s or later required", m.MinDriver)
	}
	return nil
}

var driverVersion = regexp.MustCompile(`^[0-9]+(?:\.[0-9]+)+$`)

func preflightCUDA(m Manifest) error {
	if runtime.GOOS != "linux" {
		return fmt.Errorf("CUDA requires Linux (including WSL)")
	}
	visible, set := os.LookupEnv("CUDA_VISIBLE_DEVICES")
	if set && visible != "0" {
		return fmt.Errorf("CUDA preview requires device 0; unset CUDA_VISIBLE_DEVICES or set it to 0")
	}
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return err
	}
	ram, err := availableRAM(string(data))
	if err != nil {
		return err
	}
	if ram < m.MinRAM {
		return fmt.Errorf("CUDA requires %d GiB available CPU memory; detected %d GiB", m.MinRAM>>30, ram>>30)
	}
	output, err := command("nvidia-smi", "--id=0", "--query-gpu=name,memory.free,driver_version", "--format=csv,noheader,nounits")
	if err != nil {
		return fmt.Errorf("a compatible NVIDIA driver and nvidia-smi are required: %w", err)
	}
	return checkCUDA(m, ram, strings.Split(output, ","))
}
func availableRAM(data string) (int64, error) {
	for _, line := range strings.Split(data, "\n") {
		fields := strings.Fields(line)
		if len(fields) == 3 && fields[0] == "MemAvailable:" && fields[2] == "kB" {
			value, err := strconv.ParseInt(fields[1], 10, 64)
			if err != nil || value <= 0 || value > (1<<63-1)/1024 {
				return 0, fmt.Errorf("invalid MemAvailable")
			}
			return value * 1024, nil
		}
	}
	return 0, fmt.Errorf("cannot determine available RAM")
}
