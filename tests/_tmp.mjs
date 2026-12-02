// Shared temporary directory helper for Node UI tests: probes os.tmpdir() quota/space,
// falls back cleanly to ~/.cache/runpapers/test-tmp when /tmp is constrained, and guarantees cleanup on process exit.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

let sharedProcContainer = null;
const trackedDirs = new Set();

function probeWritableMb(dirPath, minMb = 16) {
  let probeFile = null;
  const chunk = Buffer.alloc(1024 * 1024, 0);
  try {
    fs.mkdirSync(dirPath, { recursive: true });
    probeFile = path.join(dirPath, `.rp-node-probe-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    const fd = fs.openSync(probeFile, "w", 0o600);
    try {
      for (let i = 0; i < Math.max(1, minMb); i++) {
        fs.writeSync(fd, chunk);
      }
    } finally {
      fs.closeSync(fd);
    }
    return true;
  } catch {
    return false;
  } finally {
    if (probeFile) {
      try {
        fs.unlinkSync(probeFile);
      } catch {}
    }
  }
}

process.on("exit", () => {
  for (const d of trackedDirs) {
    try {
      fs.rmSync(d, { recursive: true, force: true });
    } catch {}
  }
  trackedDirs.clear();
  if (sharedProcContainer) {
    try {
      fs.rmSync(sharedProcContainer, { recursive: true, force: true });
    } catch {}
    try {
      fs.rmdirSync(path.dirname(sharedProcContainer));
    } catch {}
    sharedProcContainer = null;
  }
});

export function makeTestTmpDir(prefix = "rp-ui-") {
  let parentDir = sharedProcContainer || os.tmpdir();

  if (!sharedProcContainer && !probeWritableMb(parentDir, 16)) {
    const xdg = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
    const fallbackBase = path.join(xdg, "runpapers", "test-tmp");
    fs.mkdirSync(fallbackBase, { recursive: true });
    sharedProcContainer = fs.mkdtempSync(path.join(fallbackBase, `rp-nodetmp-${process.pid}-`));
    parentDir = sharedProcContainer;
    process.env.TMPDIR = sharedProcContainer;
    process.env.TEMP = sharedProcContainer;
    process.env.TMP = sharedProcContainer;
  }

  const tmpRoot = fs.mkdtempSync(path.join(parentDir, prefix));
  trackedDirs.add(tmpRoot);

  const cleanup = () => {
    trackedDirs.delete(tmpRoot);
    try {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    } catch {}
  };

  return { tmpRoot, cleanup };
}
