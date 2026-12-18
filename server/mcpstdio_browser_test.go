package server

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeBrowserMCPScript answers initialize/tools/list/tools/call with the request's
// own id and appends one line to the file named by $1 per process start.
const fakeBrowserMCPScript = `#!/bin/sh
echo started >> "$1"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"fake","version":"1"}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"browser_navigate","description":"open url","inputSchema":{"type":"object"}}]}}\n' "$id"
      ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"ok"}]}}\n' "$id"
      ;;
  esac
done
`

func countLines(t *testing.T, path string) int {
	t.Helper()
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return 0
	}
	if err != nil {
		t.Fatal(err)
	}
	return strings.Count(string(data), "\n")
}

func TestLazyBrowserMCPHoldsSlotOnlyOnceBrowserIsUsed(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "fake-browser-mcp.sh")
	if err := os.WriteFile(script, []byte(fakeBrowserMCPScript), 0o755); err != nil {
		t.Fatal(err)
	}
	starts := filepath.Join(dir, "starts.log")
	slotKey := "task:lazy-browser-" + t.Name()
	launchKey := stdioLaunchKey("", browserMCPName, script, nil, []string{starts, t.Name()})

	sessionCtx, cancelSession := context.WithCancel(context.Background())
	defer cancelSession()
	spawn := func(ctx context.Context) (*stdioMCPClient, error) {
		return newLocalStdioMCPClient(ctx, browserMCPName, dir, script, nil, starts)
	}

	// More concurrent sessions than browser slots: assembling them must neither
	// block nor start one process each.
	const sessions = maxSandboxBrowserMCPPerTarget + 1
	clients := make([]*lazyBrowserMCPClient, sessions)
	navigate := make([]func(context.Context) (bool, error), sessions)
	var wg sync.WaitGroup
	errs := make(chan error, sessions)
	for i := range clients {
		clients[i] = newLazyBrowserMCPClient(sessionCtx, browserMCPName, slotKey, launchKey, spawn)
		defer clients[i].Close()
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			ctx, cancel := context.WithTimeout(sessionCtx, 5*time.Second)
			defer cancel()
			tools, err := clients[i].Tools(ctx)
			if err != nil || len(tools) != 1 || tools[0].Name() != "mcp__browser__browser_navigate" {
				errs <- errors.New("unexpected tools for lazy client")
				return
			}
			navigate[i] = func(ctx context.Context) (bool, error) {
				res, err := tools[0].Call(ctx, json.RawMessage(`{}`), nil)
				return res.IsError, err
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	if got := countLines(t, starts); got != 1 {
		t.Fatalf("assembling %d sessions started %d processes, want 1 shared tools/list", sessions, got)
	}
	probes := make([]func(), 0, maxSandboxBrowserMCPPerTarget)
	for i := 0; i < maxSandboxBrowserMCPPerTarget; i++ {
		probe, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		release, err := acquireSandboxBrowserSlot(probe, slotKey)
		cancel()
		if err != nil {
			t.Fatalf("browser slot %d held before any browser call: %v", i, err)
		}
		probes = append(probes, release)
	}
	for _, release := range probes {
		release()
	}

	callCtx, cancelCalls := context.WithTimeout(sessionCtx, 5*time.Second)
	defer cancelCalls()
	for i := 0; i < maxSandboxBrowserMCPPerTarget; i++ {
		if isErr, err := navigate[i](callCtx); err != nil || isErr {
			t.Fatalf("browser call %d failed: isError=%v err=%v", i, isErr, err)
		}
	}
	// A second call reuses the started process.
	if isErr, err := navigate[0](callCtx); err != nil || isErr {
		t.Fatalf("repeated browser call failed: isError=%v err=%v", isErr, err)
	}
	if got := countLines(t, starts); got != 1+maxSandboxBrowserMCPPerTarget {
		t.Fatalf("processes started = %d, want %d", got, 1+maxSandboxBrowserMCPPerTarget)
	}

	// Every slot is in use: the next browser user waits, and the wait is cancellable.
	last := sessions - 1
	waitCtx, cancelWait := context.WithTimeout(sessionCtx, 300*time.Millisecond)
	isErr, err := navigate[last](waitCtx)
	cancelWait()
	if err != nil || !isErr {
		t.Fatalf("call beyond slot cap: isError=%v err=%v, want tool error after wait", isErr, err)
	}

	// Ending a browser session frees its slot for the waiting one.
	if err := clients[0].Close(); err != nil {
		t.Fatal(err)
	}
	if isErr, err := navigate[last](callCtx); err != nil || isErr {
		t.Fatalf("call after a slot was freed failed: isError=%v err=%v", isErr, err)
	}
	if isErr, err := navigate[0](callCtx); err != nil || !isErr {
		t.Fatalf("call on a closed session: isError=%v err=%v, want tool error", isErr, err)
	}
}

func TestStdioToolSchemaCacheRetriesFailedFetch(t *testing.T) {
	cache := &stdioToolSchemaCache{entries: map[string]*stdioToolSchemaEntry{}}
	ctx := context.Background()
	fetches := 0
	fail := func(context.Context) ([]stdioRemoteTool, error) {
		fetches++
		return nil, errors.New("boom")
	}
	ok := func(context.Context) ([]stdioRemoteTool, error) {
		fetches++
		return []stdioRemoteTool{{Name: "browser_navigate"}}, nil
	}
	if _, err := cache.load(ctx, "k", fail); err == nil {
		t.Fatal("failed fetch returned no error")
	}
	for i := 0; i < 2; i++ {
		tools, err := cache.load(ctx, "k", ok)
		if err != nil || len(tools) != 1 {
			t.Fatalf("load %d = %v, %v", i, tools, err)
		}
	}
	if fetches != 2 {
		t.Fatalf("fetches = %d, want 2 (failure is not cached, success is)", fetches)
	}
}
