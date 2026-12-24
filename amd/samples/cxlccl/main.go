// Command cxlccl runs the architecture-level CXL-CCL research model.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/sarchlab/mgpusim/v5/amd/timing/cxlccl/research"
)

func loadConfig(path string, config research.Config) (research.Config, error) {
	if path == "" {
		return config, nil
	}
	file, err := os.Open(path)
	if err != nil {
		return config, err
	}
	defer file.Close()
	decoder := json.NewDecoder(file)
	decoder.DisallowUnknownFields()
	if err = decoder.Decode(&config); err != nil {
		return config, err
	}
	var trailing any
	if err = decoder.Decode(&trailing); err != io.EOF {
		return config, fmt.Errorf("configuration has trailing content: %v", err)
	}
	return config, nil
}

func writeJSON(value any) error {
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(value)
}

func progressPrinter() research.ProgressFunc {
	return func(e research.ProgressEvent) {
		switch e.Phase {
		case "config":
			fmt.Fprintf(os.Stderr, "✓ config ok: peak=%.3fns bottleneck=%s\n",
				e.PeakTimeNS, e.Bottleneck)
		case "iteration-start":
			fmt.Fprintf(os.Stderr, "▶ iteration %d starting\n", e.Iteration)
		case "tick":
			fmt.Fprintf(os.Stderr,
				"  … iteration %d events=%d time=%.0fns consumed=%d/%d active=%d\n",
				e.Iteration, e.Events, e.TimeNS, e.Consumed, e.TotalReads, e.ActiveFlows)
		case "iteration-done":
			fmt.Fprintf(os.Stderr,
				"✓ iteration %d done: end-to-end=%.3fns peak=%.3fns efficiency=%.1f%% hbm=%dB direct=%d staged=%d verified=%v\n",
				e.Iteration, e.EndToEndNS, e.PeakTimeNS, 100*e.PeakEfficiency,
				e.PeakHBMBytes, e.DirectChunks, e.StagedChunks, e.PayloadVerified)
		case "complete":
			fmt.Fprintln(os.Stderr, "✓ complete")
		}
	}
}

func execute() error {
	configPath := flag.String("config", "", "JSON configuration overlaid on defaults")
	trace := flag.Bool("trace", false, "include synchronization and slot event trace")
	defaults := flag.Bool("defaults", false, "print default configuration and exit")
	peak := flag.Bool("peak", false, "print theoretical peak lower bound and exit")
	progress := flag.Bool("progress", false, "print human-readable progress to stderr")
	flag.Parse()
	config := research.DefaultConfig()
	if *defaults {
		return writeJSON(config)
	}
	var err error
	config, err = loadConfig(*configPath, config)
	if err != nil {
		return err
	}
	if *peak {
		p, err := research.ComputePeak(config)
		if err != nil {
			return err
		}
		if *progress {
			fmt.Fprintf(os.Stderr, "✓ peak: peak=%.3fns compute=%.3fns comm=%.3fns bottleneck=%s\n",
				p.PeakTimeNS, p.ComputeBoundNS, p.CommBoundNS, p.Bottleneck)
		}
		return writeJSON(struct {
			Config research.Config      `json:"config"`
			Peak   research.PeakMetrics `json:"peak"`
		}{Config: config, Peak: p})
	}
	var progressFunc research.ProgressFunc
	if *progress {
		progressFunc = progressPrinter()
	}
	result, err := research.RunWithProgress(config, *trace, progressFunc)
	if err != nil {
		return err
	}
	return writeJSON(result)
}
func main() {
	if err := execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
