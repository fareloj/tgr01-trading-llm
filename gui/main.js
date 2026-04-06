const { app, BrowserWindow, ipcMain } = require('electron');
const path = require('path');
const { spawn } = require('child_process');
const fs = require('fs');

let pythonProcess = null;
let mainWindow = null;
/** false = stdin JSON com gui/bridge.py (padrão). true = FastAPI src/server/llm_server.py na porta abaixo. */
const USE_HTTP_SERVER = false;
const SERVER_URL = 'http://127.0.0.1:8000';

function getProjectPythonExe() {
  const venvPythonPath = path.join(path.dirname(__dirname), '.venv', 'Scripts', 'python.exe');
  return fs.existsSync(venvPythonPath) ? venvPythonPath : 'python';
}
let serverReady = false;
let pendingCommands = [];

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    webPreferences: {
      nodeIntegration: true,
      contextIsolation: false,
    },
    title: "TGR-01: AI Investment Platform",
    backgroundColor: '#ffffff'
  });

  mainWindow.loadFile('index.html');
  mainWindow.webContents.openDevTools();
}

function startPythonBridge() {
  const pythonPath = getProjectPythonExe();
  const scriptPath = path.join(__dirname, 'bridge.py');
  
  console.log(`[ELECTRON] Starting Python Bridge using path: ${pythonPath}`);
  console.log(`[ELECTRON] Script path: ${scriptPath}`);
  
  pythonProcess = spawn(pythonPath, ['-u', scriptPath], {
    cwd: path.dirname(__dirname),
    env: { ...process.env, PYTHONNOUSERSITE: '1' }
  });

  let buffer = '';
  pythonProcess.stdout.on('data', (data) => {
    const rawData = data.toString();
    buffer += rawData;
    let lines = buffer.split(/\r?\n/);
    buffer = lines.pop(); 

    for (let line of lines) {
      line = line.trim();
      if (line === '') continue;
      
      // Tenta extrair JSON mesmo se houver lixo em volta
      let jsonStr = line;
      if (!line.startsWith('{')) {
        const match = line.match(/(\{.*\})/);
        if (match) jsonStr = match[1];
      }

      try {
        const result = JSON.parse(jsonStr);
        if (result.type !== 'system_stats') {
          console.log(`[Python JSON]: ${JSON.stringify(result)}`);
        }
        mainWindow.webContents.send('python-response', result);
      } catch (e) {
        console.log(`[Python Raw]: ${line}`);
      }
    }
  });

  pythonProcess.stderr.on('data', (data) => {
    const rawError = data.toString();
    console.error(`[PYTHON CRITICAL ERROR]: ${rawError}`);
  });
}

function startLLMServer() {
  const pythonPath = getProjectPythonExe();
  const serverScript = path.join(path.dirname(__dirname), 'src', 'server', 'llm_server.py');
  console.log(`[ELECTRON] LLM Server Python: ${pythonPath}`);
  console.log(`[ELECTRON] Script: ${serverScript}`);
  pythonProcess = spawn(pythonPath, ['-u', serverScript], {
    cwd: path.dirname(__dirname),
    env: { ...process.env, PYTHONNOUSERSITE: '1' },
  });
  pythonProcess.stderr.on('data', (data) => {
    console.error(`[LLM SERVER ERROR]: ${data.toString()}`);
  });
}

async function waitForServerReady(retries = 20, intervalMs = 500) {
  for (let i = 0; i < retries; i++) {
    try {
      const r = await fetch(SERVER_URL + '/health');
      if (r.ok) return true;
    } catch (e) {
      // Aguarda próximo ciclo
    }
    await new Promise(res => setTimeout(res, intervalMs));
  }
  return false;
}

app.whenReady().then(() => {
  createWindow();
  if (USE_HTTP_SERVER) {
    startLLMServer();
    (async () => {
      const ready = await waitForServerReady(30, 500);
      if (ready) {
        serverReady = true;
        mainWindow.webContents.send('python-response', { type: 'status_log', message: 'LLM Server inicializado.' });
        try {
          const r = await fetch(SERVER_URL + '/models');
          const j = await r.json();
          mainWindow.webContents.send('python-response', j);
          // Reprocessa comandos pendentes
          if (pendingCommands.length > 0) {
            console.log(`[HTTP] Processando comandos pendentes: ${pendingCommands.length}`);
            for (const cmd of pendingCommands) {
              ipcMain.emit('send-to-python', null, cmd);
            }
            pendingCommands = [];
          }
        } catch (e) {
          console.error('[HTTP] Falha ao obter modelos:', e);
          mainWindow.webContents.send('python-response', { error: String(e) });
        }
      } else {
        console.error('[HTTP] Servidor não respondeu ao /health');
        mainWindow.webContents.send('python-response', { error: 'Servidor LLM não iniciou.' });
      }
    })();
  } else {
    startPythonBridge();
  }

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (pythonProcess) pythonProcess.kill();
  if (process.platform !== 'darwin') app.quit();
});

// IPC handlers
ipcMain.on('send-to-python', (event, data) => {
  if (USE_HTTP_SERVER) {
    (async () => {
      try {
        if (!serverReady) {
          console.warn('[HTTP] Servidor ainda não pronto, descartando comando:', data.cmd);
          pendingCommands.push(data);
          return;
        }
        if (data.cmd === 'list_models') {
          const r = await fetch(SERVER_URL + '/models');
          const j = await r.json();
          mainWindow.webContents.send('python-response', j);
          return;
        }
        if (data.cmd === 'step') {
          const r = await fetch(SERVER_URL + '/step', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              ticker: data.ticker || 'BTC',
              model: data.model,
              history_hours: parseInt(data.history_hours || 48),
              forecast_hours: parseInt(data.forecast_hours || 2)
            })
          });
          const j = await r.json();
          mainWindow.webContents.send('python-response', j);
          return;
        }
        if (data.cmd === 'reset') {
          mainWindow.webContents.send('python-response', { type: 'status_log', message: 'Simulação resetada.' });
          return;
        }
      } catch (e) {
        console.error('[HTTP] Falha no IPC HTTP:', e);
        mainWindow.webContents.send('python-response', { error: String(e) });
      }
    })();
  } else {
    if (pythonProcess) {
      console.log(`[ELECTRON IPC] Sending to Python: ${JSON.stringify(data)}`);
      pythonProcess.stdin.write(JSON.stringify(data) + '\n');
    } else {
      console.error("[ELECTRON IPC] pythonProcess is null!");
    }
  }
});
