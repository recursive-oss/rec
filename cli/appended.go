package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
)

// Large CUDA archives follow the executable, outside Go's 2 GB data section.
const archiveMagic = "RECRT001"

type archiveSegment struct {
	Offset int64 `json:"offset"`
	Length int64 `json:"length"`
}

type executableArchive struct {
	*io.SectionReader
	file *os.File
}

func (a *executableArchive) Close() error { return a.file.Close() }

func appendedArchive(path, sha string) (io.ReadCloser, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	archive, err := readAppendedArchive(file, sha)
	if err != nil {
		return nil, errors.Join(err, file.Close())
	}
	return &executableArchive{SectionReader: archive, file: file}, nil
}

func readAppendedArchive(file *os.File, sha string) (*io.SectionReader, error) {
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() < 16 {
		return nil, fmt.Errorf("missing appended runtime footer")
	}
	var footer [16]byte
	if _, err := file.ReadAt(footer[:], info.Size()-16); err != nil {
		return nil, err
	}
	if string(footer[8:]) != archiveMagic {
		return nil, fmt.Errorf("invalid appended runtime footer")
	}
	length := binary.LittleEndian.Uint64(footer[:8])
	if length > 1024*1024 || length > uint64(info.Size()-16) {
		return nil, fmt.Errorf("invalid runtime index length")
	}
	indexStart := info.Size() - 16 - int64(length)
	var segments map[string]archiveSegment
	decoder := json.NewDecoder(io.NewSectionReader(file, indexStart, int64(length)))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&segments); err != nil {
		return nil, err
	}
	var extra any
	if decoder.Decode(&extra) != io.EOF {
		return nil, fmt.Errorf("trailing runtime index data")
	}
	segment, ok := segments[sha]
	if !ok {
		return nil, fmt.Errorf("runtime %s is absent from executable", sha)
	}
	if segment.Offset < 0 || segment.Length <= 0 || segment.Offset > indexStart || segment.Length > indexStart-segment.Offset {
		return nil, fmt.Errorf("runtime segment is outside the executable payload")
	}
	return io.NewSectionReader(file, segment.Offset, segment.Length), nil
}
