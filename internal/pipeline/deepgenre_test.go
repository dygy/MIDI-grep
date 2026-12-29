package pipeline

// @layer: unit
// @regression

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/dygy/midi-grep/internal/exec"
)

type fakeRunner struct {
	output string // written to the -o path; "" writes nothing
	err    error
	args   []string
}

func (f *fakeRunner) RunScript(_ context.Context, script string, args ...string) (*exec.Result, error) {
	f.args = append([]string{script}, args...)
	if f.err != nil {
		return nil, f.err
	}
	if f.output != "" {
		for i, a := range args {
			if a == "-o" {
				if err := os.WriteFile(args[i+1], []byte(f.output), 0o644); err != nil {
					return nil, err
				}
			}
		}
	}
	return &exec.Result{}, nil
}

func TestVerdictUsable(t *testing.T) {
	tests := []struct {
		name string
		json string
		want bool
	}{
		{"certain clap", `{"detected_genre":"brazilian_funk","confidence":0.5,"uncertain":false,"model_type":"laion_clap"}`, true},
		{"uncertain", `{"detected_genre":"trance","uncertain":true,"model_type":"laion_clap","uncertain_reasons":["margin"]}`, false},
		{"missing flag is not trusted", `{"detected_genre":"trance","model_type":"laion_clap"}`, false},
		{"fallback heuristic", `{"detected_genre":"house","uncertain":false,"model_type":"fallback"}`, false},
		{"no genre", `{"uncertain":false,"model_type":"laion_clap"}`, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v, err := parseGenreVerdict([]byte(tt.json))
			if err != nil {
				t.Fatal(err)
			}
			if got := v.Usable(); got != tt.want {
				t.Fatalf("Usable() = %v, want %v (%+v)", got, tt.want, v)
			}
		})
	}
}

// The 129.2 BPM funk track (issue #12): the hard 130-145 window called it trance; the detector's verdict is read as is.
func TestDeepGenreVerdictPassesBPMAndReadsTheVerdict(t *testing.T) {
	r := &fakeRunner{output: `{"detected_genre":"brazilian_funk","confidence":0.5,"uncertain":false,"model_type":"laion_clap"}`}
	v, err := deepGenreVerdict(context.Background(), r, "/a/original.wav", t.TempDir(), 129.2)
	if err != nil {
		t.Fatal(err)
	}
	if v.Genre != "brazilian_funk" || !v.Usable() {
		t.Fatalf("verdict = %+v", v)
	}
	joined := strings.Join(r.args, " ")
	if r.args[0] != "detect_genre_dl.py" || !strings.Contains(joined, "--bpm 129.200") {
		t.Fatalf("detector args = %v", r.args)
	}
}

func TestDeepGenreVerdictOmitsUnknownBPM(t *testing.T) {
	r := &fakeRunner{output: `{"detected_genre":"house","uncertain":false,"model_type":"laion_clap"}`}
	if _, err := deepGenreVerdict(context.Background(), r, "a.wav", t.TempDir(), 0); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(strings.Join(r.args, " "), "--bpm") {
		t.Fatalf("--bpm passed for an unknown tempo: %v", r.args)
	}
}

func TestDeepGenreVerdictErrors(t *testing.T) {
	boom := errors.New("boom")
	if _, err := deepGenreVerdict(context.Background(), &fakeRunner{err: boom}, "a.wav", t.TempDir(), 120); !errors.Is(err, boom) {
		t.Fatalf("runner error not wrapped: %v", err)
	}
	if _, err := deepGenreVerdict(context.Background(), &fakeRunner{}, "a.wav", t.TempDir(), 120); err == nil {
		t.Fatal("missing output file must be an error")
	}
	bad := &fakeRunner{output: "not json"}
	if _, err := deepGenreVerdict(context.Background(), bad, "a.wav", filepath.Join(t.TempDir()), 120); err == nil {
		t.Fatal("bad JSON must be an error")
	}
}

func TestGenreStyle(t *testing.T) {
	for genre, want := range map[string]string{
		"brazilian_funk": "electronic", "retro_wave": "synthwave", "trance": "trance", "jazz": "",
	} {
		if got := genreStyle(genre); got != want {
			t.Errorf("genreStyle(%q) = %q, want %q", genre, got, want)
		}
	}
}
