//go:build darwin

package main

import (
	"io"
	"os"
	"syscall"
)

func purgeFileCache(path string) {
	tmp := path + ".nocache"
	src, err := os.Open(path)
	if err != nil {
		return
	}
	dst, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		_ = src.Close()
		return
	}
	_, _, _ = syscall.Syscall(syscall.SYS_FCNTL, src.Fd(), syscall.F_NOCACHE, 1)
	_, _, _ = syscall.Syscall(syscall.SYS_FCNTL, dst.Fd(), syscall.F_NOCACHE, 1)

	buf := make([]byte, 262144)
	_, _ = io.CopyBuffer(dst, src, buf)
	_ = src.Close()
	_ = dst.Close()
	_ = os.Remove(path)
	_ = os.Rename(tmp, path)
}
