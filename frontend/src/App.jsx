import { useEffect, useState } from "react";

const API = "http://localhost:8000";

export default function App() {
  const [queue, setQueue] = useState([]);
  const [logs, setLogs] = useState([]);
  const [freq, setFreq] = useState(1);
  const [files, setFiles] = useState([]);

  async function refreshQueue() {
    const res = await fetch(`${API}/api/queue`);
    const data = await res.json();
    setQueue(data.items || []);
  }

  useEffect(() => {
    refreshQueue();
    const poll = setInterval(refreshQueue, 3000);
    const evt = new EventSource(`${API}/api/log`);
    evt.onmessage = (e) => setLogs((prev) => [...prev.slice(-100), JSON.parse(e.data)]);
    return () => {
      clearInterval(poll);
      evt.close();
    };
  }, []);

  async function uploadImages() {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    await fetch(`${API}/api/images`, { method: "POST", body: fd });
  }

  async function startAgent() {
    await fetch(`${API}/api/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ freq, topic: "AI automation", audience: "LinkedIn creators" }),
    });
    await fetch(`${API}/api/agent/start`, { method: "POST" });
  }

  return (
    <main style={{ maxWidth: 960, margin: "2rem auto", fontFamily: "Arial" }}>
      <h1>LinkedIn AI Agent</h1>
      <section>
        <h3>Reference Images</h3>
        <input type="file" multiple onChange={(e) => setFiles(e.target.files)} />
        <button onClick={uploadImages}>Upload</button>
      </section>
      <section>
        <h3>Agent Control</h3>
        <input type="number" min={1} value={freq} onChange={(e) => setFreq(Number(e.target.value))} />
        <button onClick={startAgent}>Start Agent</button>
        <button onClick={() => fetch(`${API}/api/agent/pause`, { method: "POST" })}>Pause</button>
      </section>
      <section>
        <h3>Approval Queue</h3>
        {queue.map((d) => (
          <div key={d.id} style={{ border: "1px solid #ddd", padding: 12, marginBottom: 10 }}>
            <textarea
              defaultValue={d.text}
              rows={6}
              style={{ width: "100%" }}
              onBlur={(e) =>
                fetch(`${API}/api/edit/${d.id}`, {
                  method: "PATCH",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ text: e.target.value }),
                })
              }
            />
            <button onClick={() => fetch(`${API}/api/approve/${d.id}`, { method: "POST" })}>Approve</button>
            <button onClick={() => fetch(`${API}/api/reject/${d.id}`, { method: "POST" })}>Reject</button>
          </div>
        ))}
      </section>
      <section>
        <h3>Logs</h3>
        <pre style={{ background: "#f5f5f5", padding: 12, maxHeight: 300, overflow: "auto" }}>
          {logs.map((l) => `${l.created_at} [${l.level}] ${l.message}`).join("\n")}
        </pre>
      </section>
    </main>
  );
}
