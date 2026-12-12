//go:build !darwin

package main

func purgeFileCache(path string) {
	// On non-macOS platforms, cache eviction is a best-effort no-op if unavailable.
	_ = path
}
