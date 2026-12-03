//go:build darwin || linux

package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// serve re-executes its own binary as the supervisor; in tests that is the test binary.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == "_supervise" {
		if err := supervise(os.Args[2:]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.b.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.b.String()
}

func TestServeLifecycle(t *testing.T) {
	if runtime.GOOS != "linux" && (runtime.GOOS != "darwin" || runtime.GOARCH != "arm64") {
		t.Skip("serving requires Apple Silicon or Linux")
	}
	// Unix socket paths are limited to 104 bytes on macOS; t.TempDir is too long.
	root, err := os.MkdirTemp("/tmp", "rec-test-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(root)
	p := dataPaths(filepath.Join(root, "data"))
	for _, dir := range []string{p.Data, p.State, p.Config} {
		if err := os.Mkdir(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	config := []byte(`{"model_type": "test"}`)
	weights := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(config) }))
	defer weights.Close()
	server, err := os.ReadFile("testdata/fake-rec-mlx")
	if err != nil {
		t.Fatal(err)
	}
	runtimeDir := filepath.Join(root, "runtime")
	if err := os.Mkdir(runtimeDir, 0700); err != nil {
		t.Fatal(err)
	}
	m := Manifest{Engine: "mlx", Schema: 1, Model: "test", Revision: "test", Development: true, OS: "darwin", Arch: "arm64", Backend: "metal",
		Context: 2048, MinRAM: 1, Entry: "config.json",
		Files:      []File{{Name: "config.json", URL: weights.URL + "/config.json", Size: int64(len(config)), SHA256: digest(config)}},
		RuntimeSHA: digest([]byte("runtime")), RuntimeFiles: []File{{Name: runtimeServer, Size: int64(len(server)), SHA256: digest(server), Executable: true}}}
	if runtime.GOOS == "linux" {
		m.Engine, m.OS, m.Arch, m.Backend = "cuda", "linux", runtime.GOARCH, "cuda"
		m.MinVRAM, m.GPUFamilies, m.MinDriver = 1, []string{"NVIDIA test GPU"}, "580.1"
		m.RuntimeFiles[0].Name = "rec-cuda"
		bin := filepath.Join(root, "bin")
		if err := os.Mkdir(bin, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte("#!/bin/sh\necho 'NVIDIA test GPU, 32768, 580.1'\n"), 0700); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
		t.Setenv("CUDA_VISIBLE_DEVICES", "0")
	}
	if err := os.WriteFile(filepath.Join(runtimeDir, m.server()), server, 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := ensureModelWithClient(context.Background(), p, m, io.Discard, weights.Client()); err != nil {
		t.Fatal(err)
	}
	weights.Close()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := listener.Addr().(*net.TCPAddr).Port
	listener.Close()

	var out lockedBuffer
	done := make(chan error, 1)
	go func() { done <- serve(context.Background(), p, m, runtimeDir, port, &out) }()
	deadline := time.Now().Add(2 * time.Minute)
	var s Status
	for !s.Ready {
		select {
		case err := <-done:
			t.Fatalf("serve exited before readiness: %v\n%s", err, out.String())
		default:
		}
		if time.Now().After(deadline) {
			t.Fatalf("not ready:\n%s", out.String())
		}
		time.Sleep(100 * time.Millisecond)
		s, _ = control(p, "status")
	}
	if !strings.Contains(out.String(), "test is ready.") || s.Endpoint != fmt.Sprintf("http://127.0.0.1:%d/v1", port) || s.Engine != m.Engine {
		t.Fatalf("wrong readiness report %+v:\n%s", s, out.String())
	}

	var again bytes.Buffer
	if err := serve(context.Background(), p, m, runtimeDir, port, &again); err != nil || !strings.Contains(again.String(), "test is already running") {
		t.Fatalf("identical run did not reuse the server: %v %s", err, again.String())
	}
	setVersion(t, "0.2.0")
	var upgraded lockedBuffer
	go func() { done <- serve(context.Background(), p, m, runtimeDir, port, &upgraded) }()
	for s.Version != "0.2.0" || !s.Ready {
		if time.Now().After(deadline) {
			t.Fatalf("a newer rec did not replace the running server:\n%s", upgraded.String())
		}
		time.Sleep(100 * time.Millisecond)
		s, _ = control(p, "status")
	}
	if !strings.Contains(upgraded.String(), "Stopping the running model") {
		t.Fatalf("output:\n%s", upgraded.String())
	}
	if err := <-done; err != nil {
		t.Fatalf("the older server: %v", err)
	}

	changed := m
	changed.Context, changed.MaxContext = 4096, 4096
	if err := serve(context.Background(), p, changed, runtimeDir, port, io.Discard); err == nil {
		t.Fatal("a different context reused the running server")
	}

	key, err := token(p, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, auth := range []string{"", "Bearer " + key} {
		req, _ := http.NewRequest("POST", s.Endpoint+"/chat/completions", strings.NewReader(`{"model":"test","messages":[]}`))
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if (resp.StatusCode == 200) != (auth != "") {
			t.Fatalf("authorization %q returned HTTP %d", auth, resp.StatusCode)
		}
	}

	if _, err := control(p, "stop"); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("serve did not stop")
	}
	if _, err := control(p, "status"); err == nil {
		t.Fatal("control socket outlived the server")
	}
	if conn, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", port)); err == nil {
		conn.Close()
		t.Fatal("engine outlived the server")
	}
}
