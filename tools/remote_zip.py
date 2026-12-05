"""Read members of a remote zip via HTTP range requests (no full download)."""
import io
import re
import subprocess
import sys
import time
import zipfile


def _curl(args: list[str], attempts: int = 5) -> bytes:
    """curl with system certificate verification; follows redirects; raises on HTTP errors.

    Retries transient failures (connection resets, occasional CDN TLS hiccups) with backoff;
    certificate verification is never disabled.
    """
    for attempt in range(attempts):
        try:
            return subprocess.run(["curl", "-sSfL", "--retry", "3", "--max-time", "300", *args],
                                  check=True, capture_output=True).stdout
        except subprocess.CalledProcessError as exc:
            if attempt == attempts - 1:
                raise
            print(f"curl failed (exit {exc.returncode}), retrying in {2 ** attempt}s", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")

class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url, self.pos = url, 0
        headers = _curl(["-I", url]).decode("latin-1").lower()
        self.size = int(re.findall(r"content-length:\s*(\d+)", headers)[-1])
        self.accept_ranges = (re.findall(r"accept-ranges:\s*(\S+)", headers) or [None])[-1]
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        data = _curl(["-r", f"{self.pos}-{end}", self.url])
        if len(data) != end - self.pos + 1:
            raise OSError(f"range request returned {len(data)} bytes, expected {end - self.pos + 1}")
        self.pos += len(data)
        return data
    def readinto(self, b):
        data = self.read(len(b)); b[:len(data)] = data; return len(data)

def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))

if __name__ == "__main__":
    f = HttpRangeFile(sys.argv[1]); print("size", f.size, "accept-ranges", f.accept_ranges)
    z = open_remote_zip(sys.argv[1])
    names = z.namelist(); print(len(names), "members")
    import collections
    dirs = collections.Counter("/".join(n.split("/")[:-1]) for n in names)
    for k, v in sorted(dirs.items()): print(f"{v:6d}  {k}")
    for n in names[:5] + [n for n in names if "mask" in n.lower()][:5]: print("  e.g.", n, z.getinfo(n).file_size)
