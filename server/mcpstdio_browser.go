package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	actool "github.com/Autumn-27/norma/tool"
)

// maxSandboxBrowserMCPPerTarget caps the live Playwright MCP processes (each
// launching its own Chromium on first use) inside one task sandbox.
const maxSandboxBrowserMCPPerTarget = 2

var (
	sandboxBrowserSlotsMu sync.Mutex
	sandboxBrowserSlots   = map[string]chan struct{}{}
)

func acquireSandboxBrowserSlot(ctx context.Context, targetKey string) (func(), error) {
	sandboxBrowserSlotsMu.Lock()
	ch, ok := sandboxBrowserSlots[targetKey]
	if !ok {
		ch = make(chan struct{}, maxSandboxBrowserMCPPerTarget)
		sandboxBrowserSlots[targetKey] = ch
	}
	sandboxBrowserSlotsMu.Unlock()
	select {
	case ch <- struct{}{}:
		var once sync.Once
		return func() {
			once.Do(func() { <-ch })
		}, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// browserToolSchemas caches the browser MCP tools/list result per launch
// configuration, so assembling a session can advertise the browser tools
// without starting a Playwright process.
var browserToolSchemas = &stdioToolSchemaCache{entries: map[string]*stdioToolSchemaEntry{}}

type stdioToolSchemaCache struct {
	mu      sync.Mutex
	entries map[string]*stdioToolSchemaEntry
}

type stdioToolSchemaEntry struct {
	ready chan struct{}
	tools []stdioRemoteTool
	err   error
}

// load returns the cached tools for key. On a miss exactly one caller runs fetch
// while concurrent callers wait for it; a failed fetch is not cached, so the next
// caller retries.
func (c *stdioToolSchemaCache) load(ctx context.Context, key string, fetch func(context.Context) ([]stdioRemoteTool, error)) ([]stdioRemoteTool, error) {
	for {
		c.mu.Lock()
		entry, ok := c.entries[key]
		if !ok {
			entry = &stdioToolSchemaEntry{ready: make(chan struct{})}
			c.entries[key] = entry
			c.mu.Unlock()
			entry.tools, entry.err = fetch(ctx)
			if entry.err != nil {
				c.mu.Lock()
				delete(c.entries, key)
				c.mu.Unlock()
			}
			close(entry.ready)
			return entry.tools, entry.err
		}
		c.mu.Unlock()
		select {
		case <-entry.ready:
			if entry.err == nil {
				return entry.tools, nil
			}
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// stdioLaunchKey identifies everything that decides which tools a stdio MCP exposes.
func stdioLaunchKey(image, server, command string, env map[string]string, args []string) string {
	key, _ := json.Marshal(struct {
		Image   string
		Server  string
		Command string
		Args    []string
		Env     map[string]string
	}{image, server, command, args, env})
	return string(key)
}

var errLazyMCPClosed = errors.New("mcp: connection closed")

// lazyBrowserMCPClient defers the task-sandbox browser MCP until the agent first
// calls a browser tool. Connecting it while assembling a session held one of the
// task's browser slots for the whole session, so every worker beyond the slot cap
// blocked before its first model turn even if it never used the browser. The slot
// now bounds what it exists for: live browser processes.
type lazyBrowserMCPClient struct {
	server    string
	launchKey string
	listTools func(context.Context) ([]stdioRemoteTool, error)
	start     func(context.Context) (*stdioMCPClient, error)
	gate      chan struct{} // serializes start; a channel keeps the slot wait cancellable

	mu     sync.Mutex
	live   *stdioMCPClient
	closed bool
}

// newLazyBrowserMCPClient binds the eventual process to sessionCtx, matching the
// lifetime an eagerly connected client had; only the slot wait follows the call ctx.
func newLazyBrowserMCPClient(sessionCtx context.Context, server, slotKey, launchKey string, spawn func(context.Context) (*stdioMCPClient, error)) *lazyBrowserMCPClient {
	return &lazyBrowserMCPClient{
		server:    server,
		launchKey: launchKey,
		listTools: func(ctx context.Context) ([]stdioRemoteTool, error) {
			// tools/list does not launch Chromium, so it needs no browser slot.
			c, err := spawn(ctx)
			if err != nil {
				return nil, err
			}
			defer c.Close()
			return c.listRemoteTools(ctx)
		},
		start: func(callCtx context.Context) (*stdioMCPClient, error) {
			release, err := acquireSandboxBrowserSlot(callCtx, slotKey)
			if err != nil {
				return nil, fmt.Errorf("wait browser sandbox slot for %s: %w", slotKey, err)
			}
			c, err := spawn(sessionCtx)
			if err != nil {
				release()
				return nil, err
			}
			c.releaseSlot = release
			return c, nil
		},
		gate: make(chan struct{}, 1),
	}
}

func (l *lazyBrowserMCPClient) Tools(ctx context.Context) ([]actool.CoreTool, error) {
	remote, err := browserToolSchemas.load(ctx, l.launchKey, l.listTools)
	if err != nil {
		return nil, err
	}
	return wrapStdioMCPTools(l.server, remote, l.call), nil
}

func (l *lazyBrowserMCPClient) call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	c, err := l.ensureStarted(ctx)
	if err != nil {
		return nil, err
	}
	return c.call(ctx, method, params)
}

func (l *lazyBrowserMCPClient) ensureStarted(ctx context.Context) (*stdioMCPClient, error) {
	select {
	case l.gate <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	defer func() { <-l.gate }()

	l.mu.Lock()
	live, closed := l.live, l.closed
	l.mu.Unlock()
	if closed {
		return nil, errLazyMCPClosed
	}
	if live != nil {
		return live, nil
	}
	c, err := l.start(ctx)
	if err != nil {
		return nil, err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		_ = c.Close()
		return nil, errLazyMCPClosed
	}
	l.live = c
	return c, nil
}

func (l *lazyBrowserMCPClient) Close() error {
	l.mu.Lock()
	l.closed = true
	live := l.live
	l.live = nil
	l.mu.Unlock()
	if live != nil {
		return live.Close()
	}
	return nil
}
