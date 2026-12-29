package pipeline

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/dygy/midi-grep/internal/exec"
)

// scriptRunner is the part of exec.Runner the genre detector call needs (a fake in tests).
type scriptRunner interface {
	RunScript(ctx context.Context, script string, args ...string) (*exec.Result, error)
}

// GenreVerdict is what scripts/python/detect_genre_dl.py concluded about a track. The detector owns the decision
// rule (a top-2 margin tested against the noise over the track's windows, and the share of windows the winner takes);
// Go only reads its `uncertain` flag - there is no confidence threshold or BPM window here.
type GenreVerdict struct {
	Genre      string
	Confidence float64
	Uncertain  bool
	Reasons    []string
	ModelType  string // laion_clap | transformers | fallback
}

// detectorOutput is the subset of the detector's JSON that Go reads. `uncertain` is a pointer: a result that does not
// say is not trusted (the same rule pipeline_helpers.py stamp applies to old detector JSON).
type detectorOutput struct {
	DetectedGenre string   `json:"detected_genre"`
	Confidence    float64  `json:"confidence"`
	Uncertain     *bool    `json:"uncertain"`
	Reasons       []string `json:"uncertain_reasons"`
	ModelType     string   `json:"model_type"`
}

// parseGenreVerdict reads the detector's `-o` JSON.
func parseGenreVerdict(data []byte) (GenreVerdict, error) {
	var out detectorOutput
	if err := json.Unmarshal(data, &out); err != nil {
		return GenreVerdict{}, fmt.Errorf("parse genre detector output: %w", err)
	}
	return GenreVerdict{
		Genre:      out.DetectedGenre,
		Confidence: out.Confidence,
		Uncertain:  out.Uncertain == nil || *out.Uncertain,
		Reasons:    out.Reasons,
		ModelType:  out.ModelType,
	}, nil
}

// Usable reports whether the verdict may replace the BPM/note heuristics: the detector named a genre, said it is not
// uncertain, and it was audio evidence (the no-CLAP fallback is a BPM/centroid guess and is always uncertain).
func (v GenreVerdict) Usable() bool {
	return v.Genre != "" && !v.Uncertain && v.ModelType != "fallback"
}

// deepGenreVerdict runs detect_genre_dl.py on audioPath. bpm (the analysed tempo, 0 = unknown) is passed along as
// the detector's recorded prior; the detector does not let it influence the score.
func deepGenreVerdict(ctx context.Context, r scriptRunner, audioPath, workDir string, bpm float64) (GenreVerdict, error) {
	outPath := filepath.Join(workDir, "genre_dl.json")
	args := []string{audioPath, "-o", outPath}
	if bpm > 0 {
		args = append(args, "--bpm", strconv.FormatFloat(bpm, 'f', 3, 64))
	}
	if _, err := r.RunScript(ctx, "detect_genre_dl.py", args...); err != nil {
		return GenreVerdict{}, fmt.Errorf("genre detector: %w", err)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		return GenreVerdict{}, fmt.Errorf("read genre detector output: %w", err)
	}
	return parseGenreVerdict(data)
}

// genreStyle maps a genre key to the sound style the Go run hands the code generator ("" = leave the style alone).
// It mirrors the --genre override switch in Execute.
func genreStyle(genre string) string {
	switch genre {
	case "brazilian_funk", "brazilian_phonk", "electro_swing":
		return "electronic"
	case "retro_wave", "synthwave":
		return "synthwave"
	case "trance", "house", "lofi":
		return genre
	}
	return ""
}
