package cache

// @layer: unit
// @regression

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// The pipeline stamps bpm / bpm_decided / genre into the same metadata.json the cache writes. Re-titling a cached
// track (UpdateTrackMetadata) or re-separating it must not wipe that stamp: before 2026-11-18 it did, and the next run
// went back to the extraction's tempo (BibiBabydoll: 150 decided, 112.5 again).
func TestUpdateTrackMetadataKeepsThePipelineStamp(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "trk")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	stamp := `{"title": "old", "bpm": 150.012, "bpm_decided": {"bpm_coarse": 150.012, "by": "test"}, "genre": "brazilian_funk"}`
	metaPath := filepath.Join(dir, "metadata.json")
	if err := os.WriteFile(metaPath, []byte(stamp), 0o644); err != nil {
		t.Fatal(err)
	}
	c := &StemCache{dir: root}
	if _, err := c.UpdateTrackMetadata("trk", "New Title", "https://youtu.be/abcdefghijk"); err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	data, err := os.ReadFile(metaPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if got["title"] != "New Title" || got["video_id"] != "abcdefghijk" {
		t.Errorf("cache fields not written: %v", got)
	}
	if got["bpm"] != 150.012 || got["genre"] != "brazilian_funk" {
		t.Errorf("pipeline stamp lost: %v", got)
	}
	if d, ok := got["bpm_decided"].(map[string]any); !ok || d["bpm_coarse"] != 150.012 {
		t.Errorf("bpm_decided lost: %v", got["bpm_decided"])
	}
}

func TestWriteTrackMetadataCreatesTheFile(t *testing.T) {
	p := filepath.Join(t.TempDir(), "metadata.json")
	if err := writeTrackMetadata(p, TrackMetadata{Title: "T", URL: "u"}); err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	data, _ := os.ReadFile(p)
	if err := json.Unmarshal(data, &got); err != nil || got["title"] != "T" {
		t.Fatalf("got %v (%v)", got, err)
	}
}

// Issue #13: the extraction's bpm/key/duration/genre_go reach the track metadata.json; the stamp's keys are never
// touched, and a stamped (refined) bpm is not replaced by a later extraction's estimate.
func TestMergeAnalysisMetadata(t *testing.T) {
	read := func(p string) map[string]any {
		t.Helper()
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		m := map[string]any{}
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		return m
	}
	a := AnalysisMetadata{BPM: 129.2, Key: "C# minor", Duration: 181.5, GenreGo: "brazilian_funk"}

	t.Run("fresh track keeps the cache fields", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "metadata.json")
		if err := writeTrackMetadata(p, TrackMetadata{Title: "T", URL: "u"}); err != nil {
			t.Fatal(err)
		}
		if err := mergeAnalysisMetadata(p, a); err != nil {
			t.Fatal(err)
		}
		m := read(p)
		if m["title"] != "T" || m["bpm"] != 129.2 || m["key"] != "C# minor" || m["duration"] != 181.5 || m["genre_go"] != "brazilian_funk" {
			t.Fatalf("metadata = %v", m)
		}
		if _, ok := m["genre"]; ok {
			t.Fatal("`genre` belongs to the stamp")
		}
	})

	t.Run("stamp survives", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "metadata.json")
		stamp := `{"bpm": 150.012, "bpm_method": "phase (drums.wav)", "key": "A minor", "duration": 200,
			"genre": "house", "genre_basis": "label", "bpm_decided": {"bpm_coarse": 150}}`
		if err := os.WriteFile(p, []byte(stamp), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := mergeAnalysisMetadata(p, a); err != nil {
			t.Fatal(err)
		}
		m := read(p)
		if m["bpm"] != 150.012 || m["key"] != "A minor" || m["duration"] != 200.0 || m["genre"] != "house" || m["genre_basis"] != "label" {
			t.Fatalf("stamp was changed: %v", m)
		}
		if m["bpm_decided"] == nil || m["genre_go"] != "brazilian_funk" {
			t.Fatalf("metadata = %v", m)
		}
	})

	t.Run("zero values are not written", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "metadata.json")
		if err := mergeAnalysisMetadata(p, AnalysisMetadata{}); err != nil {
			t.Fatal(err)
		}
		if m := read(p); len(m) != 0 {
			t.Fatalf("metadata = %v", m)
		}
	})
}
