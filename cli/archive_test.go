package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestUnpackStreamIntegrity(t *testing.T) {
	body := []byte("a pinned runtime executable")
	var encoded bytes.Buffer
	gz := gzip.NewWriter(&encoded)
	tarWriter := tar.NewWriter(gz)
	if err := tarWriter.WriteHeader(&tar.Header{Name: "server", Size: int64(len(body)), Mode: 0700, Typeflag: tar.TypeReg}); err != nil {
		t.Fatal(err)
	}
	if _, err := tarWriter.Write(body); err != nil {
		t.Fatal(err)
	}
	if err := tarWriter.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	m := Manifest{}
	m.RuntimeSHA = digest(encoded.Bytes())
	m.RuntimeFiles = []File{{Name: "server", Size: int64(len(body)), SHA256: digest(body), Executable: true}}
	dest := t.TempDir()
	if err := unpackStream(bytes.NewReader(encoded.Bytes()), dest, m); err != nil {
		t.Fatal(err)
	}
	actual, err := os.ReadFile(filepath.Join(dest, "server"))
	if err != nil || !bytes.Equal(actual, body) {
		t.Fatal("wrong extracted data", err)
	}
	for _, kind := range []string{"hash", "gzip-crc", "truncated", "trailing"} {
		t.Run(kind, func(t *testing.T) {
			data := append([]byte(nil), encoded.Bytes()...)
			manifest := m
			switch kind {
			case "hash":
				manifest.RuntimeSHA = strings.Repeat("0", 64)
			case "gzip-crc":
				data[len(data)-8] ^= 1
				manifest.RuntimeSHA = digest(data)
			case "truncated":
				data = data[:len(data)-1]
				manifest.RuntimeSHA = digest(data)
			case "trailing":
				data = append(data, []byte("not another gzip member")...)
				manifest.RuntimeSHA = digest(data)
			}
			if err := unpackStream(bytes.NewReader(data), t.TempDir(), manifest); err == nil {
				t.Fatal("accepted damaged archive")
			}
		})
	}
}

func TestAppendedArchive(t *testing.T) {
	body := []byte("a pinned CUDA executable")
	var encoded bytes.Buffer
	gz := gzip.NewWriter(&encoded)
	tarWriter := tar.NewWriter(gz)
	if err := tarWriter.WriteHeader(&tar.Header{Name: "cuda-server", Size: int64(len(body)), Mode: 0700, Typeflag: tar.TypeReg}); err != nil {
		t.Fatal(err)
	}
	if _, err := tarWriter.Write(body); err != nil {
		t.Fatal(err)
	}
	if err := tarWriter.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	m := Manifest{}
	m.RuntimeSHA = digest(encoded.Bytes())
	m.RuntimeFiles = []File{{Name: "cuda-server", Size: int64(len(body)), SHA256: digest(body), Executable: true}}
	path := filepath.Join(t.TempDir(), "rec")
	prefix := []byte("executable fixture")
	write := func(segment archiveSegment, magic string, indexLength uint64) {
		t.Helper()
		index, err := json.Marshal(map[string]archiveSegment{m.RuntimeSHA: segment})
		if err != nil {
			t.Fatal(err)
		}
		if indexLength == 0 {
			indexLength = uint64(len(index))
		}
		var footer [8]byte
		binary.LittleEndian.PutUint64(footer[:], indexLength)
		data := append(append(append(append([]byte(nil), prefix...), encoded.Bytes()...), index...), footer[:]...)
		data = append(data, magic...)
		if err := os.WriteFile(path, data, 0700); err != nil {
			t.Fatal(err)
		}
	}
	segment := archiveSegment{Offset: int64(len(prefix)), Length: int64(encoded.Len())}
	write(segment, archiveMagic, 0)
	stream, err := appendedArchive(path, m.RuntimeSHA)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	dest := t.TempDir()
	if err := unpackStream(stream, dest, m); err != nil {
		t.Fatal(err)
	}
	actual, err := os.ReadFile(filepath.Join(dest, "cuda-server"))
	if err != nil || !bytes.Equal(actual, body) {
		t.Fatal("wrong extracted data", err)
	}
	if _, err := appendedArchive(path, strings.Repeat("0", 64)); err == nil {
		t.Fatal("accepted unknown runtime")
	}
	for _, kind := range []string{"magic", "index", "bounds"} {
		t.Run(kind, func(t *testing.T) {
			switch kind {
			case "magic":
				write(segment, "BADMAGIC", 0)
			case "index":
				write(segment, archiveMagic, ^uint64(0))
			case "bounds":
				write(archiveSegment{Offset: 1 << 60, Length: 1}, archiveMagic, 0)
			}
			if _, err := appendedArchive(path, m.RuntimeSHA); err == nil {
				t.Fatal("accepted invalid runtime footer")
			}
		})
	}
}

func TestUnpackStreamReaderFailure(t *testing.T) {
	if err := unpackStream(io.MultiReader(bytes.NewReader([]byte{0x1f, 0x8b}), failingReader{}), t.TempDir(), Manifest{}); err == nil {
		t.Fatal("discarded reader failure")
	}
}

type failingReader struct{}

func (failingReader) Read([]byte) (int, error) { return 0, fmt.Errorf("controlled read failure") }
