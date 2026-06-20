import React, { useEffect, useState } from "react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line,
} from "recharts";
import { api, login } from "./api.js";

const card = {
  background: "#1e293b", borderRadius: 12, padding: 16, margin: 8,
  flex: 1, minWidth: 180,
};
const PAGES = ["Overview", "Heatmap", "Customers", "Ask RetailSense", "Notes"];

export default function App() {
  const [authed, setAuthed] = useState(!!localStorage.getItem("rs_token"));
  const [page, setPage] = useState("Overview");
  if (!authed) return <Login onOk={() => setAuthed(true)} />;
  return (
    <div style={{ display: "flex", minHeight: "100vh" }}>
      <nav style={{ width: 190, background: "#1e293b", padding: 16 }}>
        <h2 style={{ color: "#38bdf8" }}>RetailSense</h2>
        {PAGES.map((p) => (
          <div key={p} onClick={() => setPage(p)}
            style={{
              padding: "10px 12px", borderRadius: 8, cursor: "pointer",
              marginBottom: 4,
              background: page === p ? "#0ea5e9" : "transparent",
            }}>{p}</div>
        ))}
      </nav>
      <main style={{ flex: 1, padding: 24 }}>
        {page === "Overview" && <Overview />}
        {page === "Heatmap" && <Heatmap />}
        {page === "Customers" && <Customers />}
        {page === "Ask RetailSense" && <Chat />}
        {page === "Notes" && <Notes />}
      </main>
    </div>
  );
}

function Login({ onOk }) {
  const [id, setId] = useState("owner");
  const [pw, setPw] = useState("");
  const [err, setErr] = useState("");
  const submit = async () => {
    try {
      const r = await login(id, pw);
      if (r.token) onOk(); else setErr("Login failed");
    } catch { setErr("Login failed"); }
  };
  return (
    <div style={{ display: "grid", placeItems: "center", height: "100vh" }}>
      <div style={{ ...card, maxWidth: 320 }}>
        <h2>RetailSense Login</h2>
        <input value={id} onChange={(e) => setId(e.target.value)}
          placeholder="user id" style={inp} />
        <input type="password" value={pw} onChange={(e) => setPw(e.target.value)}
          placeholder="password" style={inp}
          onKeyDown={(e) => e.key === "Enter" && submit()} />
        <button onClick={submit} style={btn}>Sign in</button>
        {err && <p style={{ color: "#f87171" }}>{err}</p>}
      </div>
    </div>
  );
}
const inp = {
  width: "100%", padding: 10, margin: "6px 0", borderRadius: 8,
  border: "1px solid #334155", background: "#0f172a", color: "#e2e8f0",
};
const btn = {
  width: "100%", padding: 10, marginTop: 8, borderRadius: 8, border: 0,
  background: "#0ea5e9", color: "white", cursor: "pointer", fontWeight: 600,
};

function Overview() {
  const [s, setS] = useState(null);
  const [conv, setConv] = useState([]);
  const [alerts, setAlerts] = useState([]);
  useEffect(() => {
    api("/api/analytics/summary").then(setS).catch(() => {});
    api("/api/analytics/conversion").then(setConv).catch(() => {});
    api("/api/alerts/active?minutes=1440").then(setAlerts).catch(() => {});
  }, []);
  return (
    <div>
      <h1>Daily Overview</h1>
      <div style={{ display: "flex", flexWrap: "wrap" }}>
        <Stat label="Visitors today" value={s?.visitors} />
        <Stat label="Yesterday" value={s?.visitors_yesterday} />
        <Stat label="Reached billing" value={s?.reached_billing} />
        <Stat label="Conversion" value={s ? `${s.conversion_pct}%` : "…"} />
        <Stat label="Active alerts" value={alerts.length} />
      </div>
      <div style={card}>
        <h3>Conversion, last 7 days</h3>
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={conv.map((d) => ({
            ...d, day: new Date(d.day * 1000).toLocaleDateString("en-IN", { weekday: "short" }),
          }))}>
            <XAxis dataKey="day" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" />
            <Tooltip />
            <Line dataKey="conversion_pct" stroke="#38bdf8" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div style={card}>
        <h3>Alerts (24h)</h3>
        {alerts.length === 0 && <p>No active alerts.</p>}
        {alerts.map((a) => (
          <div key={a.id} style={{
            padding: 8, borderLeft: `4px solid ${a.priority === "HIGH" ? "#f87171" : "#facc15"}`,
            marginBottom: 6, background: "#0f172a", borderRadius: 6,
          }}>
            <b>{a.alert_type}</b> — {a.message}
            <div style={{ color: "#94a3b8", fontSize: 13 }}>{a.suggested_action}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
const Stat = ({ label, value }) => (
  <div style={card}>
    <div style={{ color: "#94a3b8" }}>{label}</div>
    <div style={{ fontSize: 32, fontWeight: 700 }}>{value ?? "…"}</div>
  </div>
);

function Heatmap() {
  const [hm, setHm] = useState(null);
  const [zones, setZones] = useState([]);
  useEffect(() => {
    api("/api/analytics/heatmap").then(setHm).catch(() => {});
    api("/api/analytics/zones").then(setZones).catch(() => {});
  }, []);
  return (
    <div>
      <h1>Store Heatmap</h1>
      {hm && (
        <div style={{
          display: "grid", gap: 1, width: 500,
          gridTemplateColumns: `repeat(${hm.grid}, 1fr)`,
        }}>
          {hm.cells.flatMap((row, i) => row.map((v, j) => (
            <div key={`${i}-${j}`} title={v} style={{
              aspectRatio: "1", borderRadius: 1,
              background: v > 0 ? `rgba(56,189,248,${0.15 + 0.85 * v})` : "#1e293b",
            }} />
          )))}
        </div>
      )}
      <div style={card}>
        <h3>Zone performance (7 days)</h3>
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={zones}>
            <XAxis dataKey="zone" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" />
            <Tooltip />
            <Bar dataKey="unique_visitors" fill="#38bdf8" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function Customers() {
  const [regs, setRegs] = useState([]);
  const [churned, setChurned] = useState([]);
  useEffect(() => {
    api("/api/customers/regulars").then(setRegs).catch(() => {});
    api("/api/customers/churned?days=2").then(setChurned).catch(() => {});
  }, []);
  return (
    <div>
      <h1>Customer Intelligence</h1>
      <div style={card}>
        <h3 style={{ color: "#f87171" }}>At risk ({churned.length})</h3>
        <table style={{ width: "100%", textAlign: "left" }}>
          <thead><tr><th>Name</th><th>Days absent</th><th>Risk</th></tr></thead>
          <tbody>
            {churned.map((c) => (
              <tr key={c.global_id}>
                <td>{c.name || `#${c.global_id.slice(-4)}`}</td>
                <td>{c.days_absent}</td>
                <td>{Math.round(c.churn_risk * 100)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div style={card}>
        <h3>Regulars ({regs.length})</h3>
        <table style={{ width: "100%", textAlign: "left" }}>
          <thead><tr><th>Name</th><th>Visits</th><th>Avg gap (days)</th><th>Last seen</th></tr></thead>
          <tbody>
            {regs.map((c) => (
              <tr key={c.global_id}>
                <td>{c.name || `#${c.global_id.slice(-4)}`}</td>
                <td>{c.visit_count}</td>
                <td>{c.avg_visit_gap_days?.toFixed(1) ?? "—"}</td>
                <td>{new Date(c.last_seen * 1000).toLocaleString("en-IN")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Chat() {
  const [q, setQ] = useState("");
  const [msgs, setMsgs] = useState([]);
  const ask = async () => {
    if (!q.trim()) return;
    const question = q;
    setQ("");
    setMsgs((m) => [...m, { who: "you", text: question }]);
    const r = await api("/api/query", {
      method: "POST", body: JSON.stringify({ question }),
    });
    setMsgs((m) => [...m, { who: "rs", text: r.answer, source: r.source }]);
  };
  return (
    <div>
      <h1>Ask RetailSense</h1>
      <p style={{ color: "#94a3b8" }}>
        Hindi, Hinglish ya English — kuch bhi pucho. e.g. "aaj kitne log aaye?"
      </p>
      <div style={{ ...card, minHeight: 300 }}>
        {msgs.map((m, i) => (
          <div key={i} style={{
            textAlign: m.who === "you" ? "right" : "left", margin: "8px 0",
          }}>
            <span style={{
              display: "inline-block", padding: "8px 12px", borderRadius: 10,
              background: m.who === "you" ? "#0ea5e9" : "#334155",
              whiteSpace: "pre-wrap", maxWidth: "80%",
            }}>{m.text}</span>
            {m.source && <div style={{ fontSize: 11, color: "#64748b" }}>{m.source}</div>}
          </div>
        ))}
      </div>
      <div style={{ display: "flex", gap: 8, margin: 8 }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} style={{ ...inp, margin: 0 }}
          onKeyDown={(e) => e.key === "Enter" && ask()} placeholder="Type your question…" />
        <button onClick={ask} style={{ ...btn, width: 100, marginTop: 0 }}>Ask</button>
      </div>
    </div>
  );
}

function Notes() {
  const [notes, setNotes] = useState([]);
  const [filter, setFilter] = useState("");
  useEffect(() => {
    api(`/api/notes?days=14${filter ? `&note_type=${filter}` : ""}`)
      .then(setNotes).catch(() => {});
  }, [filter]);
  const colors = {
    complaint: "#f87171", absence_reason: "#facc15",
    product_gap: "#a78bfa", positive: "#4ade80", general: "#94a3b8",
  };
  return (
    <div>
      <h1>Worker Notes</h1>
      <select value={filter} onChange={(e) => setFilter(e.target.value)}
        style={{ ...inp, width: 220 }}>
        <option value="">All types</option>
        {Object.keys(colors).map((t) => <option key={t} value={t}>{t}</option>)}
      </select>
      {notes.map((n) => (
        <div key={n.id} style={{ ...card, borderLeft: `4px solid ${colors[n.note_type]}` }}>
          <b style={{ color: colors[n.note_type] }}>{n.note_type}</b> — {n.note_text}
          <div style={{ color: "#64748b", fontSize: 12 }}>
            {n.worker_id} · {new Date(n.created_at * 1000).toLocaleString("en-IN")}
          </div>
        </div>
      ))}
      {notes.length === 0 && <p>No notes in the last 14 days.</p>}
    </div>
  );
}
