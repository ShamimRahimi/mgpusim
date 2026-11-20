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

func execute() error {
	configPath := flag.String("config", "", "JSON configuration overlaid on defaults")
	trace := flag.Bool("trace", false, "include synchronization and slot event trace")
	defaults := flag.Bool("defaults", false, "print default configuration and exit")
	flag.Parse()
	config := research.DefaultConfig()
	if *defaults {
		return json.NewEncoder(os.Stdout).Encode(config)
	}
	if *configPath != "" {
		file, err := os.Open(*configPath)
		if err != nil {
			return err
		}
		defer file.Close()
		decoder := json.NewDecoder(file)
		decoder.DisallowUnknownFields()
		if err = decoder.Decode(&config); err != nil {
			return err
		}
		var trailing any
		if err = decoder.Decode(&trailing); err != io.EOF {
			return fmt.Errorf("configuration has trailing content: %v", err)
		}
	}
	result, err := research.Run(config, *trace)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(result)
}
func main() {
	if err := execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
