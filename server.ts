import { spawn, type ChildProcess } from 'child_process';
import fs from 'fs';
import http from 'http';
import net from 'net';
import path from 'path';

const PORT = 3000;
const STREAMLIT_PORT = 8501;
const STREAMLIT_HOST = '127.0.0.1';

function resolvePythonExecutable(): string {
  const venvPython = path.resolve(process.cwd(), '.venv', 'bin', 'python');
  if (fs.existsSync(venvPython)) {
    return venvPython;
  }
  return 'python3';
}

function startStreamlit(): ChildProcess {
  const pythonBin = resolvePythonExecutable();
  const proc = spawn(
    pythonBin,
    [
      '-m',
      'streamlit',
      'run',
      'app/streamlit_app.py',
      '--server.port',
      String(STREAMLIT_PORT),
      '--server.address',
      STREAMLIT_HOST,
      '--server.headless',
      'true',
      '--server.enableCORS',
      'false',
      '--server.enableXsrfProtection',
      'false',
      '--browser.gatherUsageStats',
      'false',
    ],
    {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
    },
  );

  proc.stdout?.on('data', (chunk: Buffer) => {
    process.stdout.write(`[streamlit] ${chunk.toString()}`);
  });
  proc.stderr?.on('data', (chunk: Buffer) => {
    process.stderr.write(`[streamlit] ${chunk.toString()}`);
  });
  proc.on('exit', (code) => {
    console.error(`[streamlit] exited with code ${code}`);
  });

  return proc;
}

const streamlitProc = startStreamlit();

const server = http.createServer((req, res) => {
  const options: http.RequestOptions = {
    hostname: STREAMLIT_HOST,
    port: STREAMLIT_PORT,
    path: req.url,
    method: req.method,
    headers: {
      ...req.headers,
      host: `${STREAMLIT_HOST}:${STREAMLIT_PORT}`,
    },
  };

  const proxyReq = http.request(options, (proxyRes) => {
    res.writeHead(proxyRes.statusCode ?? 200, proxyRes.headers);
    proxyRes.pipe(res, { end: true });
  });

  proxyReq.on('error', () => {
    if (!res.headersSent) {
      res.writeHead(503, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(
        '<!doctype html><html><body style="background:#0b0f17;color:#f8fafc;font-family:sans-serif;padding:2rem;">' +
          '<h2>Starting CSE SL20 Analytics (Streamlit)...</h2>' +
          '<p>Warming up Python ML models. This page refreshes automatically.</p>' +
          '<script>setTimeout(()=>location.reload(),1500);</script></body></html>',
      );
    }
  });

  req.pipe(proxyReq, { end: true });
});

server.on('upgrade', (req, clientSocket, head) => {
  const upstreamSocket = net.connect(STREAMLIT_PORT, STREAMLIT_HOST, () => {
    let rawHeaders = `${req.method} ${req.url} HTTP/${req.httpVersion}\r\n`;
    for (let i = 0; i < req.rawHeaders.length; i += 2) {
      const name = req.rawHeaders[i];
      const val =
        name.toLowerCase() === 'host'
          ? `${STREAMLIT_HOST}:${STREAMLIT_PORT}`
          : req.rawHeaders[i + 1];
      rawHeaders += `${name}: ${val}\r\n`;
    }
    rawHeaders += '\r\n';
    upstreamSocket.write(rawHeaders);
    if (head.length > 0) {
      upstreamSocket.write(head);
    }
    upstreamSocket.pipe(clientSocket);
    clientSocket.pipe(upstreamSocket);
  });

  upstreamSocket.on('error', () => {
    clientSocket.destroy();
  });
  clientSocket.on('error', () => {
    upstreamSocket.destroy();
  });
});

function shutdown() {
  streamlitProc.kill('SIGTERM');
  server.close(() => process.exit(0));
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Proxy server listening on http://0.0.0.0:${PORT} -> Streamlit ${STREAMLIT_HOST}:${STREAMLIT_PORT}`);
});
