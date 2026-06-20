import React, { useEffect, useRef, useState } from "react";

const card = {
  background: "#1e293b", borderRadius: 12, padding: 14, margin: "10px 0",
};
const inp = {
  width: "100%", padding: 12, margin: "6px 0", borderRadius: 8,
  border: "1px solid #334155", background: "#0f172a", color: "#e2e8f0",
  boxSizing: "border-box",
};
const btn = {
  width: "100%", padding: 12, marginTop: 6, borderRadius: 8, border: 0,
  background: "#0ea5e9", color: "white", fontWeight: 700, cursor: "pointer",
};

const token = () => localStorage.getItem("rs_token") || "";
const workerId = () => localStorage.getItem("rs_worker") || "";

async function api(path, opts = {}) {
  const r = await fetch(path, {
    ...opts,
    headers: { "Content-Type": "application/json",
      Authorization: `Bearer ${token()}` },
  });
  return r.json();
}

export default function App() {
  const [authed, setAuthed] = useState(!!token());
  if (!authed) return <Login onOk={() => setAuthed(true)} />;
  return <Main />;
}

function Login({ onOk }) {
  const [id, setId] = useState("worker1");
  const [pw, setPw] = useState("");
  const [err, setErr] = useState("");
  const go = async () => {
    const r = await fetch("/api/auth/login", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ worker_id: id, password: pw }),
    }).then((x) => x.json());
    if (r.token) {
      localStorage.setItem("rs_token", r.token);
      localStorage.setItem("rs_worker", id);
      onOk();
    } else setErr("Login failed");
  };
  return (
    <div style={{ padding: 24, maxWidth: 400, margin: "10vh auto" }}>
      <h2 style={{ color: "#38bdf8" }}>RetailSense Worker</h2>
      <input style={inp} value={id} onChange={(e) => setId(e.target.value)} placeholder="worker id" />
      <input style={inp} type="password" value={pw} onChange={(e) => setPw(e.target.value)}
        placeholder="password" onKeyDown={(e) => e.key === "Enter" && go()} />
      <button style={btn} onClick={go}>Sign in</button>
      {err && <p style={{ color: "#f87171" }}>{err}</p>}
    </div>
  );
}

function Main() {
  const [alerts, setAlerts] = useState([]);
  const [noteFor, setNoteFor] = useState(null);
  const wsRef = useRef(null);

  useEffect(() => {
    api("/api/alerts/active").then((a) => Array.isArray(a) && setAlerts(a));
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(
      `${proto}://${location.host}/ws/alerts/${workerId()}?token=${token()}`);
    ws.onmessage = (ev) => {
      const a = JSON.parse(ev.data);
      setAlerts((prev) => [a, ...prev]);
      if (Notification.permission === "granted")
        new Notification("RetailSense", { body: a.message });
      if (navigator.vibrate) navigator.vibrate(200);
    };
    wsRef.current = ws;
    if (Notification.permission === "default") Notification.requestPermission();
    return () => ws.close();
  }, []);

  const ack = async (id) => {
    await api(`/api/alerts/${id}/ack`, { method: "POST" });
    setAlerts((prev) => prev.filter((a) => a.id !== id));
  };

  return (
    <div style={{ padding: 16, maxWidth: 480, margin: "0 auto" }}>
      <h2 style={{ color: "#38bdf8" }}>Alerts</h2>
      {alerts.length === 0 && <p style={{ color: "#94a3b8" }}>No active alerts.</p>}
      {alerts.map((a) => (
        <div key={a.id} style={{
          ...card,
          borderLeft: `5px solid ${a.priority === "HIGH" ? "#f87171" : "#facc15"}`,
        }}>
          <b>{a.message}</b>
          <div style={{ color: "#94a3b8", margin: "6px 0" }}>{a.suggested_action}</div>
          <div style={{ display: "flex", gap: 8 }}>
            <button style={{ ...btn, marginTop: 0 }} onClick={() => ack(a.id)}>Done ✓</button>
            <button style={{ ...btn, marginTop: 0, background: "#334155" }}
              onClick={() => setNoteFor(a)}>+ Note</button>
          </div>
        </div>
      ))}
      {noteFor && <NoteSheet alert={noteFor} onClose={() => setNoteFor(null)} />}
    </div>
  );
}

function NoteSheet({ alert, onClose }) {
  const [text, setText] = useState("");
  const [type, setType] = useState("general");
  const recRef = useRef(null);

  const startVoice = () => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return;
    const rec = new SR();
    rec.lang = "hi-IN";
    rec.onresult = (e) => setText((t) => t + e.results[0][0].transcript);
    rec.start();
    recRef.current = rec;
  };

  const save = async () => {
    if (!alert.customer_global_id) { onClose(); return; }
    await api(`/api/customers/${alert.customer_global_id}/notes`, {
      method: "POST",
      body: JSON.stringify({ note_text: text, note_type: type }),
    });
    onClose();
  };

  return (
    <div style={{
      position: "fixed", inset: 0, background: "rgba(0,0,0,.6)",
      display: "grid", placeItems: "end center",
    }} onClick={onClose}>
      <div style={{ ...card, width: "94%", maxWidth: 460, marginBottom: 0 }}
        onClick={(e) => e.stopPropagation()}>
        <h3>Note about customer</h3>
        <textarea style={{ ...inp, height: 70 }} value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="1-2 lines… (or use voice)" />
        <select style={inp} value={type} onChange={(e) => setType(e.target.value)}>
          {["general", "absence_reason", "complaint", "positive", "product_gap"]
            .map((t) => <option key={t}>{t}</option>)}
        </select>
        <div style={{ display: "flex", gap: 8 }}>
          <button style={{ ...btn, background: "#334155" }} onClick={startVoice}>🎤 Voice</button>
          <button style={btn} onClick={save}>Save</button>
        </div>
      </div>
    </div>
  );
}
