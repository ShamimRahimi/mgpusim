package research

import "testing"

func TestRunWithProgressEmitsLifecycleEvents(t *testing.T) {
	c := testConfig()
	var phases []string
	var done ProgressEvent
	result, err := RunWithProgress(c, false, func(e ProgressEvent) {
		phases = append(phases, e.Phase)
		if e.Phase == "iteration-done" {
			done = e
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"config", "iteration-start", "iteration-done", "complete"}
	if len(phases) < len(want) {
		t.Fatalf("short progress sequence: %v", phases)
	}
	for i := range want {
		if phases[i] != want[i] {
			t.Fatalf("progress[%d]=%s want %s (all=%v)", i, phases[i], want[i], phases)
		}
	}
	if done.TotalReads == 0 || done.Consumed != done.TotalReads {
		t.Fatalf("unexpected done event: %+v", done)
	}
	if !done.PayloadVerified || done.PeakTimeNS <= 0 || done.EndToEndNS <= 0 {
		t.Fatalf("missing done metrics: %+v", done)
	}
	if result.Iterations[0].PeakTimeNS != result.Peak.PeakTimeNS {
		t.Fatal("progress changed result peak")
	}
}

func TestRunWithNilProgressStillWorks(t *testing.T) {
	c := testConfig()
	first := runTest(t, c, false)
	second, err := RunWithProgress(c, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if first.Iterations[0].EndToEndNS != second.Iterations[0].EndToEndNS {
		t.Fatal("progress path changed timing")
	}
}
