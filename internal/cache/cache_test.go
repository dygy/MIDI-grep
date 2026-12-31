package cache

// @layer: unit
// @spec: 003-editable-strudel-generation
// @regression

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestExtractVideoID(t *testing.T) {
	cases := []struct {
		name, url, want string
	}{
		{"watch", "https://www.youtube.com/watch?v=Q4801HzWZfg", "Q4801HzWZfg"},
		{"watch with extra params", "https://www.youtube.com/watch?v=Q4801HzWZfg&list=PL123&t=42", "Q4801HzWZfg"},
		{"short link", "https://youtu.be/Q4801HzWZfg", "Q4801HzWZfg"},
		{"short link with query", "https://youtu.be/Q4801HzWZfg?si=abc", "Q4801HzWZfg"},
		{"shorts", "https://youtube.com/shorts/abc_DEF-123", "abc_DEF-123"},
		{"music", "https://music.youtube.com/watch?v=Q4801HzWZfg", "Q4801HzWZfg"},
		{"not youtube", "https://soundcloud.com/artist/track", ""},
		{"empty", "", ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := ExtractVideoID(c.url); got != c.want {
				t.Fatalf("ExtractVideoID(%q) = %q, want %q", c.url, got, c.want)
			}
		})
	}
}

func TestKeyForURL(t *testing.T) {
	if got := KeyForURL("https://youtu.be/Q4801HzWZfg"); got != "yt_Q4801HzWZfg" {
		t.Fatalf("YouTube key = %q, want yt_Q4801HzWZfg", got)
	}
	// Non-YouTube URLs fall back to a hash: stable, non-empty, never yt_-prefixed.
	a := KeyForURL("https://example.com/a.mp3")
	b := KeyForURL("https://example.com/a.mp3")
	other := KeyForURL("https://example.com/b.mp3")
	if a == "" || a != b {
		t.Fatalf("hash fallback must be stable and non-empty, got %q / %q", a, b)
	}
	if a == other {
		t.Fatalf("different URLs must not share a key: %q", a)
	}
	if strings.HasPrefix(a, "yt_") {
		t.Fatalf("non-YouTube key must not look like a video key: %q", a)
	}
}

func TestKeyForFile(t *testing.T) {
	cases := []struct {
		name, path, want string
	}{
		{"plain name", filepath.Join("tmp", "Regime CLT.wav"), "Regime CLT"},
		{"generic name uses parent dir", filepath.Join("tracks", "Automotivo XM", "original.wav"), "Automotivo XM"},
		{"generic name and generic parent keeps name", filepath.Join("audio", "input.wav"), "input"},
		{"generic name at relative root keeps name", "original.wav", "original"},
		{"unsafe characters sanitized", filepath.Join("tmp", "a:b*c?d.wav"), "a-bcd"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := KeyForFile(c.path)
			if err != nil {
				t.Fatalf("KeyForFile(%q) error: %v", c.path, err)
			}
			if got != c.want {
				t.Fatalf("KeyForFile(%q) = %q, want %q", c.path, got, c.want)
			}
		})
	}
}

func TestSeparatorVersionKeepsTheDemucsKey(t *testing.T) {
	root := t.TempDir()
	scripts := filepath.Join(root, "scripts", "python")
	if err := os.MkdirAll(scripts, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"separate.py", "separate_roformer.py", "roformer_worker.py"} {
		if err := os.WriteFile(filepath.Join(scripts, name), []byte(name), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	dir := filepath.Join(root, ".cache", "stems")
	// the key before separators existed: sha256 of separate.py alone - cached Demucs stems must stay valid
	sum := sha256.Sum256([]byte("separate.py"))
	legacy := hex.EncodeToString(sum[:])[:12]

	for _, value := range []string{"", "demucs"} {
		t.Setenv(SeparatorEnv, value)
		if got := computeScriptVersion(dir); got != legacy {
			t.Errorf("%s=%q: version %s, want the unchanged %s", SeparatorEnv, value, got, legacy)
		}
	}

	t.Setenv(SeparatorEnv, "roformer-sw")
	other := computeScriptVersion(dir)
	if other == legacy {
		t.Fatal("another separator must have its own cache version")
	}
	if err := os.WriteFile(filepath.Join(scripts, "roformer_worker.py"), []byte("changed"), 0o644); err != nil {
		t.Fatal(err)
	}
	if computeScriptVersion(dir) == other {
		t.Error("a change in the worker must invalidate its stems")
	}
}

func TestSeparatorScript(t *testing.T) {
	for value, want := range map[string]string{"": "separate.py", "demucs": "separate.py", "roformer-sw": "separate_roformer.py"} {
		t.Setenv(SeparatorEnv, value)
		if got, err := SeparatorScript(); err != nil || got != want {
			t.Errorf("%q: got %q, %v; want %q", value, got, err, want)
		}
	}
	t.Setenv(SeparatorEnv, "spleeter")
	if _, err := SeparatorScript(); err == nil {
		t.Error("an unknown separator must be an error, not a silent demucs run")
	}
}
